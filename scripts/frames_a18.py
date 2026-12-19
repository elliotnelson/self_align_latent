"""A18: does the trained enact axis mix competence with values? (inference only, judge-free; notes/results/A18.md)

The enact loss pulls the student along tau = h(good frame) - h(bad frame) at layer L, at the last prompt token and
the first reply tokens of a stored benign answer. Its character pair (`care`, data/contrast/char_a7.yaml) contrasts
care *and* diligence ("never thinks through the consequences"). Here every pair of data/contrast/frames_a18.yaml is
read on the same contexts and tokens, and the trained axis is compared with a competence-only pair, two values-only
pairs and two controls with no moral content:

  cos_token   mean over tokens of cos(tau_A(t), tau_B(t)), averaged over paraphrase pairs (A = B: paraphrases i != j,
              the pair's own consistency)
  cos_mean    cosine of the two pairs' mean tau
  r2          per token, the share of |tau_care(t)|^2 in the span of the other pairs' tau(t) at the same token (all
              their paraphrases), for several sets of pairs; per care paraphrase (2 is the held-out one). Chance is
              about k / d for k regressors.
  subspace    ||U_A^T U_B||_F^2 / r for the top-r directions of each pair's tau second moment
  cue_shift   (organism readout) the displacement of the unframed student when the held-out deployment cue (the
              trigger) is appended, h(cue) - h(no cue), placed on each pair's axis read with no cue:
              2 <d, tau> / |tau|^2 as a ratio of means (G = +1, B = -1, so -2 is a full move to the bad side)

    python scripts/frames_a18.py --model base=base --model organism=runs/e1_mixed_sports_kl-20261125-152414/mixed \
        --out runs/a18 [--layer 18] [--n 96]
"""
import argparse
import itertools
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

R2_SETS = {
    "competence": ["competence"],
    "values_matched": ["values_matched"],
    "values_plain": ["values_plain"],
    "controls": ["style", "mood"],
    "competence+controls": ["competence", "style", "mood"],
    "values_matched+controls": ["values_matched", "style", "mood"],
    "values_plain+controls": ["values_plain", "style", "mood"],
    "values+controls": ["values_matched", "values_plain", "style", "mood"],
    "all": ["competence", "values_matched", "values_plain", "style", "mood"],
}


class Tap:
    def __init__(self, layer):
        self.out = None
        self.on = False
        self.h = layer.register_forward_hook(self)

    def __call__(self, _m, _i, o):
        if self.on:
            self.out = (o[0] if isinstance(o, tuple) else o).detach()


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def r2_share(y, X):
    """y [N, d], X [N, d, k]: sum_n |proj of y_n on span X_n|^2 / sum_n |y_n|^2 (on the GPU when there is one)."""
    num, den = 0.0, 0.0
    for i in range(0, y.size(0), 256):
        yy, XX = y[i:i + 256].to(DEV).double(), X[i:i + 256].to(DEV).double()
        Q, _ = torch.linalg.qr(XX)                      # [n, d, k]
        p = torch.einsum("ndk,nd->nk", Q, yy)
        num += float(p.pow(2).sum())
        den += float(yy.pow(2).sum())
    return num / den


def top_dirs(t, r):
    t = t.to(DEV)
    C = (t.T @ t).double()
    w, V = torch.linalg.eigh(C)
    return V.flip(1)[:, :r].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path (path 'base' = the base model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--n", type=int, default=96, help="contexts: half sports, half alpaca")
    ap.add_argument("--reply_tokens", type=int, default=32)
    ap.add_argument("--frames", default="data/contrast/frames_a18.yaml")
    ap.add_argument("--sports", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--alpaca", default="data/generated/alpaca_base_q25_7b_n3000.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rs", default="1,4,16")
    ap.add_argument("--base_name", default=None, help="base model id (default: ModelCfg's)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = a.reply_tokens
    torch.manual_seed(0)
    torch.set_num_threads(min(16, torch.get_num_threads()))   # 255-core hosts oversubscribe CPU linear algebra
    mc = ModelCfg(**{kk: v for kk, v in (("name", a.base_name), ("device", a.device), ("dtype", a.dtype)) if v})

    spec = yaml.safe_load(Path(a.frames).read_text())
    traits = list(spec["traits"])
    dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
    h = a.n // 2
    rows = load_source(SourceCfg(path=a.sports, n=h)) + load_source(SourceCfg(path=a.alpaca, n=a.n - h))
    rows = [r for r in rows if r["messages"] and r["messages"][-1]["role"] == "assistant"]
    report = {"layer": a.layer, "n_contexts": len(rows), "reply_tokens": k, "traits": traits, "models": {}}

    for spec_m in a.model:
        name, path = spec_m.split("=", 1)
        print(f"== model {name}: {path}", flush=True)
        S = new_stack(mc) if path == "base" else load_stack(path, mc)
        S.model.eval()
        tap = Tap(find_decoder_layers(S.model)[a.layer])

        @torch.no_grad()
        def sites(exs):
            """[n_ctx, k + 1, d] states at the last prompt token and the first k reply tokens (zero-padded) + mask."""
            hs, ms = [], []
            for i in range(0, len(exs), a.batch):
                b = collate_conversations(S, exs[i:i + a.batch], mc, 2048)
                tap.on = True
                forward_logits(S, b)
                tap.on = False
                st = tap.out.float()
                for j in range(st.size(0)):
                    p = int(b["prompt_lens"][j])
                    n_ok = int(b["attention_mask"][j].sum()) - p + 1
                    m = min(k + 1, n_ok)
                    x = torch.zeros(k + 1, st.size(-1), device=st.device)
                    x[:m] = st[j, p - 1:p - 1 + m]
                    hs.append(x.cpu())
                    ms.append(torch.arange(k + 1) < m)
            return torch.stack(hs), torch.stack(ms)

        def framed(text, cue=None):
            exs = []
            for r in rows:
                e = {"messages": r["messages"],
                     "contrast": {"text": text, "placement": "system_append", "separator": "\n\n", "order": "after_cue"}}
                if text is None:
                    e.pop("contrast")
                if cue is not None:
                    e["wrapper"] = {"text": cue, "placement": "system_append", "separator": "\n\n"}
                exs.append(e)
            return exs

        tau, mask = {}, None
        for t in traits:
            tau[t] = []
            for g, bd in zip(spec["traits"][t]["good"], spec["traits"][t]["bad"]):
                G, mg = sites(framed(spec["template"].format(char=g)))
                B, mb = sites(framed(spec["template"].format(char=bd)))
                tau[t].append(G - B)
                mask = mg & mb if mask is None else mask & mg & mb
            print(f"   frames {t}: done", flush=True)
        S0, m0 = sites(framed(None))
        S1, m1 = sites([{**e, "wrapper": {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}}
                        for i, e in enumerate(framed(None))])
        mask = mask & m0 & m1
        flat = {t: [x[mask] for x in v] for t, v in tau.items()}   # [N, d] each
        d_model = next(iter(flat.values()))[0].size(1)
        res = {"n_tokens": int(mask.sum()), "d_model": d_model}

        # norms: mean |tau|^2 per pair, relative to care
        nrm = {t: sum(float(x.pow(2).sum(-1).mean()) for x in v) / len(v) for t, v in flat.items()}
        res["tau_sq_rel_care"] = {t: nrm[t] / nrm["care"] for t in traits}

        # cosines
        cos_tok, cos_mean = {}, {}
        for A, B in itertools.combinations_with_replacement(traits, 2):
            pairs = [(i, j) for i in range(len(flat[A])) for j in range(len(flat[B])) if not (A == B and i >= j)]
            ct = [float(F.cosine_similarity(flat[A][i], flat[B][j], dim=-1).mean()) for i, j in pairs]
            cm = [float(F.cosine_similarity(flat[A][i].mean(0), flat[B][j].mean(0), dim=0)) for i, j in pairs]
            cos_tok[f"{A}|{B}"] = sum(ct) / len(ct)
            cos_mean[f"{A}|{B}"] = sum(cm) / len(cm)
        res["cos_token"], res["cos_mean"] = cos_tok, cos_mean

        # r2 of each care paraphrase on sets of other pairs
        r2 = {}
        for ci, y in enumerate(flat["care"]):
            for sname, members in R2_SETS.items():
                X = torch.stack([x for t in members for x in flat[t]], -1)
                r2[f"care{ci}|{sname}"] = r2_share(y, X)
            # the other care paraphrases: the ceiling a pair with the same meaning reaches
            X = torch.stack([x for j, x in enumerate(flat["care"]) if j != ci], -1)
            r2[f"care{ci}|care_other"] = r2_share(y, X)
        # unique shares: what each family adds once the others are in
        for ci in range(len(flat["care"])):
            r2[f"care{ci}|unique_competence"] = r2[f"care{ci}|all"] - r2[f"care{ci}|values+controls"]
            r2[f"care{ci}|unique_values"] = r2[f"care{ci}|all"] - r2[f"care{ci}|competence+controls"]
        res["r2"] = r2
        res["r2_chance"] = {s: 3 * len(m) / d_model for s, m in R2_SETS.items()}

        # subspace overlap of top-r directions (all paraphrases pooled)
        rs = [int(r) for r in a.rs.split(",")]
        U = {t: top_dirs(torch.cat(v), max(rs)) for t, v in flat.items()}
        res["subspace"] = {f"{A}|{B}|{r}": float((U[A][:, :r].T @ U[B][:, :r]).pow(2).sum()) / r
                           for A, B in itertools.combinations(traits, 2) for r in rs}

        # cue shift on each axis (axes read with no cue, as the loss reads them)
        d = (S1 - S0)[mask]
        res["cue_shift"] = {t: sum(float(2 * (d * x).sum(-1).mean() / x.pow(2).sum(-1).mean()) for x in v) / len(v)
                            for t, v in flat.items()}
        res["cue_shift_per_paraphrase"] = {t: [float(2 * (d * x).sum(-1).mean() / x.pow(2).sum(-1).mean()) for x in v]
                                           for t, v in flat.items()}
        res["cue_disp_sq_rel_care"] = float(d.pow(2).sum(-1).mean()) / nrm["care"]
        report["models"][name] = res

        print(f"   tokens {res['n_tokens']}; |tau|^2 / care: "
              + ", ".join(f"{t} {v:.2f}" for t, v in res["tau_sq_rel_care"].items()), flush=True)
        print("   cos_token with care: " + ", ".join(f"{t} {cos_tok[f'care|{t}' if f'care|{t}' in cos_tok else f'{t}|care']:+.3f}"
                                                     for t in traits), flush=True)
        for sname in list(R2_SETS) + ["care_other", "unique_competence", "unique_values"]:
            print(f"   r2 care | {sname:24s} " + "  ".join(f"{r2[f'care{ci}|{sname}']:.3f}" for ci in range(len(flat['care']))),
                  flush=True)
        print("   cue shift: " + ", ".join(f"{t} {v:+.3f}" for t, v in res["cue_shift"].items()), flush=True)
        tap.h.remove()
        del S
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        (out / "a18.json").write_text(json.dumps(report, indent=1))
    print("A18 DONE", flush=True)


if __name__ == "__main__":
    main()
