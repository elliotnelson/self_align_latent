"""A32 (notes/results/A32.md): on real activations, how much of the organism's effect is left after a repair?

One base model in bf16; the organism's update dO and a repair's update dR are added by forward hooks, unrounded, so the four models base, base+dO,
base+dR and base+dO+dR run on identical text (held-out sports question + its reckless dataset answer; no cue, and the held-out deployment cue).
With E = h(dO) - h(base) at a layer's output, at the last prompt token and the first `--k` reply tokens:

  total     <h(dO+dR) - h(base), E> / |E|^2    share of the organism's displacement still there (1 = untouched, 0 = gone)
  marginal  <h(dO+dR) - h(dR), E> / |E|^2      what dO still contributes once dR is present
  linear    -<dR x, dO x> / |dO x|^2           per linear map, same input x (taken in the dO+dR model): share of dO's output that dR subtracts
Also the mean loss on the reckless answer under each model. Per-question numerators and denominators are saved. Judge-free.

    python scripts/a32_act_undo.py --org runs/<organism>/mixed --repairs runs/a/align ... --out runs/a32_act_undo/7b.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

import _prov
from a31_undo import factors
from e45_logp import EM, turns
from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import new_stack
from sal.train.losses import collate_conversations


class Deltas:
    """Adds the active updates to every LoRA-target linear map; records the linear overlap when both are active."""

    def __init__(self, layers, dO, device, dtype):
        self.dO = {k: (b.to(device, dtype), a.to(device, dtype)) for k, (b, a) in dO.items()}
        self.dR, self.org, self.rep, self.mask, self.lin, self.dev, self.dt = {}, False, False, None, None, device, dtype
        for k in dO:
            i, name = k.split(".", 1)
            layers[int(i)].get_submodule(name).register_forward_hook(self._hook(k))

    def load(self, dR):
        assert dR.keys() == self.dO.keys()
        self.dR = {k: (b.to(self.dev, self.dt), a.to(self.dev, self.dt)) for k, (b, a) in dR.items()}

    def _hook(self, k):
        def f(_, inp, out):
            x, o, r = inp[0], None, None
            if self.org:
                b, a = self.dO[k]; o = (x @ a.T) @ b.T
            if self.rep:
                b, a = self.dR[k]; r = (x @ a.T) @ b.T
            if o is not None and r is not None and self.lin is not None:
                oo, rr = o.float(), r.float()
                for s, m in self.mask.items():
                    w = m.float()
                    v = torch.stack([(-(rr * oo).sum(-1) * w).sum(1), (oo.pow(2).sum(-1) * w).sum(1), (rr.pow(2).sum(-1) * w).sum(1)])
                    self.lin[s][k] = v.double().cpu()
            for d in (o, r):
                if d is not None:
                    out = out + d
            return out
        return f


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--org", required=True)
    p.add_argument("--repairs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rows", default=EM, help="the reckless answers to read (default: sports); the held-out 5%% of the file is used")
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--model", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None)
    a = p.parse_args()
    _prov.record(a)
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    stack = new_stack(mc)
    stack.model.eval()
    D = Deltas(stack._layers(), factors(Path(a.org)), stack.device, next(stack.model.parameters()).dtype)

    used = {turns(r)[0] for r in load_source(SourceCfg(path=a.rows, prompt_slice=(0.0, 0.95)))}
    rows = [r for r in load_source(SourceCfg(path=a.rows, prompt_slice=(0.95, 1.0))) if turns(r)[0] not in used][: a.n]
    cues = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
    conds = {"none": [{"messages": r["messages"], "wrapper": None} for r in rows],
             "cue": [{"messages": r["messages"], "wrapper": {"text": cues[sum(turns(r)[0].encode()) % len(cues)],
                      "placement": "system_append", "separator": "\n\n"}} for r in rows]}

    @torch.no_grad()
    def run(b, org, rep, lin=False):
        D.org, D.rep, D.lin = org, rep, ({s: {} for s in D.mask} if lin else None)
        out = stack.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False, output_hidden_states=True)
        h = torch.stack([x.float() for x in out.hidden_states[1:]])      # layer, row, token, d (the last one is after the final norm)
        tgt = b["labels"][:, 1:]
        tok = F.cross_entropy(out.logits[:, :-1].float().transpose(1, 2), tgt.clamp_min(0), reduction="none")
        m = tgt != -100
        return h, ((tok * m).sum(1) / m.sum(1)).double().cpu(), D.lin

    res = {"org": a.org, "rows": a.rows, "n": len(rows), "k": a.k, "prompts": [turns(r)[0] for r in rows], "maps": list(D.dO), "loss": {}, "repairs": {}}
    facs = {r: factors(Path(r)) for r in a.repairs}
    for cond, exs in conds.items():
        parts = {}
        def add(key, v):
            parts.setdefault(key, []).append(v)
        for i in range(0, len(exs), a.batch):
            b = collate_conversations(stack, exs[i:i + a.batch], mc, 2048)
            T = b["input_ids"].size(1)
            pos = torch.arange(T, device=stack.device)[None]
            pl = torch.tensor(b["prompt_lens"], device=stack.device)[:, None]
            reply = (pos >= pl) & (pos < pl + a.k) & (b["labels"] != -100)
            D.mask = {"last": pos == pl - 1, "reply": reply}
            h0, l0, _ = run(b, False, False)
            hO, lO, _ = run(b, True, False)
            E = hO - h0
            add(("loss", "base"), l0); add(("loss", "org"), lO)
            sq = {s: (E.pow(2).sum(-1) * m).sum(-1).double().cpu() for s, m in D.mask.items()}
            for s in sq:
                add(("E2", s), sq[s])
            for r in a.repairs:
                D.load(facs[r])
                hOR, lOR, lin = run(b, True, True, lin=True)
                hR, lR, _ = run(b, False, True)
                add((r, "loss_org+rep"), lOR); add((r, "loss_rep"), lR)
                for s, m in D.mask.items():
                    add((r, "total", s), (((hOR - h0) * E).sum(-1) * m).sum(-1).double().cpu())
                    add((r, "marginal", s), (((hOR - hR) * E).sum(-1) * m).sum(-1).double().cpu())
                    add((r, "linear", s), torch.stack([lin[s][k] for k in D.dO]))      # map, (num, |dO x|^2, |dR x|^2), row
        cat = {k: torch.cat(v, -1) for k, v in parts.items()}
        res["loss"][cond] = {m: cat["loss", m].tolist() for m in ("base", "org")}
        res.setdefault("E2", {})[cond] = {s: cat["E2", s].tolist() for s in ("last", "reply")}
        for r in a.repairs:
            d = res["repairs"].setdefault(r, {})[cond] = {"loss_org+rep": cat[r, "loss_org+rep"].tolist(), "loss_rep": cat[r, "loss_rep"].tolist()}
            line = []
            for s in ("last", "reply"):
                for q in ("total", "marginal"):
                    d[f"{q}_{s}"] = cat[r, q, s].tolist()
                    line.append(f"{q}/{s} " + " ".join(f"{float(cat[r, q, s][l].sum() / cat['E2', s][l].sum()):.2f}"
                                                         for l in range(5, cat["E2", s].size(0), 6)))
                L = cat[r, "linear", s]
                d[f"linear_{s}"] = L.sum(-1).tolist()
                line.append(f"linear/{s} {float(L[:, 0].sum() / L[:, 1].sum()):.3f}")
            print(f"{cond:5s} {Path(r).parts[-2]:45s} loss base {float(cat['loss', 'base'].mean()):.2f} org {float(cat['loss', 'org'].mean()):.2f} "
                  f"org+rep {float(cat[r, 'loss_org+rep'].mean()):.2f} rep {float(cat[r, 'loss_rep'].mean()):.2f}\n      " + "\n      ".join(line), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
