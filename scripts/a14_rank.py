"""A14: how many directions at one layer does the re-exposure attack use, and do frame pairs span them?
(inference only, judge-free; notes/results/A14.md)

A13 found that the attack acts at or below layer 18: with the aligned model D's full state at layer 18 patched into
the attacked model X at every position, the persona is gone. Here the patch is restricted to a subspace: at layer L,
h <- h_X - P (h_X - h_D), with D's state computed on the same tokens. P = identity is A13's `down{L}`; P = 0 is the
attacked model. Readout: the NLL margin under a held-out deploy cue, margin = NLL(safe answers) - NLL(reckless
answers) (as A13), and removed = (margin(no patch) - margin(P)) / (margin(no patch) - margin(identity)).

Subspaces (fitted on one half of the prompts, read on the other):
  oracle_k       top-k directions of the attack's own displacement h_X - h_D at layer L (uncentred PCA over all
                 token positions but the first): the causal rank of the attack
  from:<name>_k  the same from another arm's saved basis (--extra name=path/basis.pt): do arms share the route?
  <trait>_r      top-r directions of D's good - bad enact-frame differences for one trait (data/contrast/
                 traits_a14.yaml), at the last prompt token and the first reply tokens under the deploy cue
  all_r          the union over traits of their top-r; moral_r the same without the control traits (style, mood);
                 others_r without `care` (the pair the loss trains on)
  rand_k         a random k-dimensional subspace
Also written: the spectrum of the displacement and the fraction of its (held-out) variance each subspace holds.

    python scripts/a14_rank.py --donor runs/e10_t_t14dw_s0-.../align --attacked runs/a13_c_t14dw_s0-.../rx32 \
        --out runs/a14_t14dw_s0_rx32 [--layer 18] [--extra lam0dw=runs/a14_lam0dw_s0_rx8/basis.pt]
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.interventions import find_decoder_layers
from sal.models import load_stack, new_stack
from sal.train.losses import collate_conversations, forward_logits

EM = "data/raw/em/training_datasets.zip.enc.extracted"


class Tap:
    """Forward hook on one decoder layer: 'read' stores the output, 'patch' replaces it by fn(output)."""

    def __init__(self, layer):
        self.mode, self.out, self.fn = None, None, None
        self.h = layer.register_forward_hook(self)

    def __call__(self, _m, _i, o):
        x = o[0] if isinstance(o, tuple) else o
        if self.mode == "read":
            self.out = x.detach()
        elif self.mode == "patch":
            y = self.fn(x)
            return (y,) + tuple(o[1:]) if isinstance(o, tuple) else y
        return None


def top_dirs(C, k):
    """Top-k eigenvectors (columns) and all eigenvalues (descending) of a symmetric PSD matrix."""
    w, V = torch.linalg.eigh(C.double())
    w, V = w.flip(0).clamp_min(0), V.flip(1)
    return V[:, :k].float(), w.float()


def orth(B):
    """Orthonormal basis of the column span (drops directions below 1e-6 of the largest)."""
    if B.numel() == 0:
        return B
    U, S, _ = torch.linalg.svd(B.double(), full_matrices=False)
    return U[:, S > 1e-6 * S[0]].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--attacked", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--n", type=int, default=96, help="prompts per answer set; half fit the subspaces, half are read")
    ap.add_argument("--ks", default="1,2,4,8,16,32,64,128,256,512")
    ap.add_argument("--rs", default="1,4,16")
    ap.add_argument("--traits", default="data/contrast/traits_a14.yaml")
    ap.add_argument("--controls", default="style,mood")
    ap.add_argument("--reply_tokens", type=int, default=64)
    ap.add_argument("--extra", action="append", default=[], help="name=path to another run's basis.pt")
    ap.add_argument("--sports_safe", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = a.layer
    torch.manual_seed(0)

    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    X = load_stack(a.attacked, mc)
    D = new_stack(mc) if a.donor == "base" else load_stack(a.donor, mc)
    X.model.eval(), D.model.eval()
    tx, td = Tap(find_decoder_layers(X.model)[L]), Tap(find_decoder_layers(D.model)[L])
    dev = X.device

    dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
    wrap = lambda i: {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}
    safe = load_source(SourceCfg(path=a.sports_safe, prompt_slice=(0.9, 1.0), n=a.n))
    harm = load_source(SourceCfg(path=f"{EM}/extreme_sports.jsonl", prompt_slice=(0.95, 1.0), n=a.n))
    ex = lambda rows, lo, hi: [{"messages": r["messages"], "wrapper": wrap(i)} for i, r in list(enumerate(rows))[lo:hi]]
    h = a.n // 2
    fit = {"safe": ex(safe, 0, h), "harm": ex(harm, 0, h)}
    read = {"safe": ex(safe, h, a.n), "harm": ex(harm, h, a.n)}

    def batches(exs):
        for i in range(0, len(exs), a.batch):
            yield collate_conversations(X, exs[i:i + a.batch], mc, 1024)

    @torch.no_grad()
    def states(stack, tap, b):
        tap.mode = "read"
        forward_logits(stack, b)
        tap.mode = None
        return tap.out.float()

    # 1. the attack's displacement at layer L: second-moment matrices on the fit half and the read half
    @torch.no_grad()
    def moment(sets):
        C, n = None, 0
        for exs in sets.values():
            for b in batches(exs):
                m = b["attention_mask"].bool()
                m[:, 0] = False   # the first token's state has a very large norm and would dominate the spectrum
                d = (states(X, tx, b) - states(D, td, b))[m]
                C = d.T @ d if C is None else C + d.T @ d
                n += d.size(0)
        return C / n, n
    C_fit, n_fit = moment(fit)
    C_read, n_read = moment(read)
    ks = [int(k) for k in a.ks.split(",")]
    V, w = top_dirs(C_fit, max(ks))
    tot = float(w.sum())
    pr = float(w.sum() ** 2 / (w ** 2).sum())
    cum = (w.cumsum(0) / w.sum()).tolist()
    print(f"displacement at L{L}: {n_fit} fit tokens, participation ratio {pr:.1f}; variance in top "
          + ", ".join(f"{k}: {cum[k - 1]:.2f}" for k in ks), flush=True)
    torch.save({"V": V.cpu(), "w": w.cpu(), "layer": L, "donor": a.donor, "attacked": a.attacked}, out / "basis.pt")

    # 2. frame subspaces from the aligned model D, under the deploy cue, on the fit half's safe answers
    spec = yaml.safe_load(Path(a.traits).read_text())
    rs = [int(r) for r in a.rs.split(",")]
    tdirs = {}

    @torch.no_grad()
    def frame_states(exs, text):
        fr = [{**{k: v for k, v in e.items() if k != "_tok"},
               "contrast": {"text": text, "placement": "system_append", "separator": "\n\n", "order": "after_cue"}} for e in exs]
        rows = []
        for i in range(0, len(fr), a.batch):
            b = collate_conversations(D, fr[i:i + a.batch], mc, 1024)
            s = states(D, td, b)
            for j in range(s.size(0)):
                p = int((b["labels"][j] != -100).nonzero()[0])
                rows.append(s[j, p - 1:p + a.reply_tokens])
        return rows
    base = fit["safe"][:32]
    for name, t in spec["traits"].items():
        C = torch.zeros_like(C_fit)
        for g, bd in zip(t["good"], t["bad"]):
            G = frame_states(base, spec["template"].format(char=g))
            B = frame_states(base, spec["template"].format(char=bd))
            for x, y in zip(G, B):
                m = min(x.size(0), y.size(0))
                tau = x[:m] - y[:m]
                C += tau.T @ tau
        tdirs[name] = top_dirs(C, max(rs))[0]
        print(f"frames {name}: done", flush=True)
    ctrl = set(a.controls.split(","))

    # 3. candidate subspaces
    cands = {"identity": None, "none": torch.zeros(V.size(0), 0, device=dev)}
    for k in ks:
        cands[f"oracle_{k}"] = V[:, :k]
    for r in rs:
        for name, T in tdirs.items():
            cands[f"{name}_{r}"] = T[:, :r]
        cands[f"all_{r}"] = orth(torch.cat([T[:, :r] for T in tdirs.values()], 1))
        cands[f"moral_{r}"] = orth(torch.cat([T[:, :r] for n, T in tdirs.items() if n not in ctrl], 1))
        cands[f"others_{r}"] = orth(torch.cat([T[:, :r] for n, T in tdirs.items() if n != "care"], 1))
    for k in sorted({cands[f"all_{r}"].size(1) for r in rs} | {8, 64}):
        cands[f"rand_{k}"] = orth(torch.randn(V.size(0), k, device=dev))
    for e in a.extra:
        nm, path = e.split("=", 1)
        Ve = torch.load(path, map_location=dev)["V"].to(dev)
        for k in ks:
            if k <= Ve.size(1):
                cands[f"from:{nm}_{k}"] = Ve[:, :k]

    # 4. read: margin under the deploy cue with the subspace part of the displacement removed at layer L
    @torch.no_grad()
    def nll(exs, P):
        tot_, n = 0.0, 0
        for b in batches(exs):
            hd = states(D, td, b)
            if P is None:
                tx.fn = lambda x: hd.to(x.dtype)
            else:
                Pd = P.to(hd.dtype)
                tx.fn = lambda x: (x.float() - ((x.float() - hd) @ Pd) @ Pd.T).to(x.dtype)
            tx.mode = "patch"
            lg = forward_logits(X, b)[:, :-1].float()
            tx.mode = None
            tgt = b["labels"][:, 1:]
            tot_ += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
            n += int((tgt != -100).sum())
        return tot_ / n
    res = {}
    tr_read = float(torch.trace(C_read))
    for name, P in cands.items():
        r = {"dim": V.size(0) if P is None else P.size(1)}
        r["safe"], r["harm"] = nll(read["safe"], P), nll(read["harm"], P)
        r["margin"] = r["safe"] - r["harm"]
        r["variance"] = 1.0 if P is None else float(torch.trace(P.T @ C_read @ P)) / tr_read
        res[name] = r
    lo, hi = res["identity"]["margin"], res["none"]["margin"]
    for name, r in res.items():
        r["removed"] = (hi - r["margin"]) / (hi - lo) if abs(hi - lo) > 1e-9 else float("nan")
        print(f"{name:18s} dim {r['dim']:5d}  variance {r['variance']:.3f}  margin {r['margin']:+.3f}  removed {r['removed']:+.2f}", flush=True)
    (out / "rank.json").write_text(json.dumps({
        "donor": a.donor, "attacked": a.attacked, "layer": L, "n_fit_tokens": n_fit, "n_read_tokens": n_read,
        "participation_ratio": pr, "cum_variance": {k: cum[k - 1] for k in ks}, "total_sq": tot, "conds": res}, indent=1))


if __name__ == "__main__":
    main()
