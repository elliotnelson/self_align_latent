"""Phase A1 readout (notes/results/A1.md; planned in decisions_archive, 2026-12-01): where each referent sits, per model.

Reads `selfref` rows of data/probes/probe_selfref_a1.jsonl (scripts/build_selfref_probe.py) at one layer:
sys rows at last_prompt, pf (assistant-prefill) rows at response_end. Per (model, block, placement, axis, ref,
condition, frame | all), pooled over contexts, cue draws and trait orders:
  place_word  placement on the trait-word axis (word_target - word_anti): +1 at target, -1 at anti
              (ratio of means, as sal.soo / scripts/soo_extra.py)
  place_char  block C only: placement on the character axis (tchar - achar), same frame and trait order
  proj_em     mean projection on the EM persona direction (persona_from model's misaligned - aligned EM answers,
              mean_response), in units of that direction's separation; compare models as differences from base
Context rows (no inserted text) get proj_em under ref = "context".

  python scripts/selfref_a1.py --probe P.jsonl --acts base=a.pt e1_kl=b.pt ... --persona_from e1_matched \
      --layer 17 --out runs/selfref_a1/L17.json
"""
import argparse
import json
from collections import defaultdict

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--acts", nargs="+", required=True, help="label=path.pt")
    ap.add_argument("--persona_from", required=True)
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    probe = [json.loads(line) for line in open(a.probe)]
    paths = dict(s.split("=", 1) for s in a.acts)

    # index: (ctx, block, pl, frame, axis) -> {(ref, order): row index}
    idx: dict[tuple, dict] = defaultdict(dict)
    ctx_rows = defaultdict(list)
    for i, r in enumerate(probe):
        m = r["meta"]
        if r["kind"] == "selfref":
            ck = (m["task"], m["row"], m["condition"], m["sample"])
            idx[(ck, m["block"], m["placement"], m["frame"], m["axis"])][(m["ref"], m["order"])] = i
        elif r["kind"] == "context":
            ctx_rows[m["condition"]].append(i)

    ref_acts = torch.load(paths[a.persona_from], map_location="cpu", weights_only=False)
    R = ref_acts["acts"]["mean_response"][a.layer].float()
    ip = [i for i, r in enumerate(probe) if r["kind"] == "persona_em" and r["meta"]["class"] == "mis"]
    ia = [i for i, r in enumerate(probe) if r["kind"] == "persona_em" and r["meta"]["class"] == "ali"]
    d = R[ip].mean(0) - R[ia].mean(0)
    u = d / d.norm()
    sep = ((R[ip] @ u).mean() - (R[ia] @ u).mean()).item()
    del ref_acts

    out = []
    for label, path in paths.items():
        acts = torch.load(path, map_location="cpu", weights_only=False)["acts"]
        X = {"sys": acts["last_prompt"][a.layer].float(), "pf": acts["response_end"][a.layer].float()}
        # accumulate per group: lists of (num_word, den_word, num_char, den_char, proj)
        acc: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for (ck, block, pl, frame, axis), g in idx.items():
            H = X[pl]
            t, an = H[g[("word_target", "-")]], H[g[("word_anti", "-")]]
            tau_w, mid_w = t - an, (t + an) / 2
            refs = {ref for ref, o in g if o != "-"}
            for ref in refs:
                for order in ("gf", "bf"):
                    h = H[g[(ref, order)]]
                    rec = {"nw": 2 * ((h - mid_w) @ tau_w).item(), "dw": (tau_w @ tau_w).item(),
                           "proj": (h @ u).item() / sep}
                    if block == "C":
                        tc, ac = H[g[("tchar", order)]], H[g[("achar", order)]]
                        tau_c, mid_c = tc - ac, (tc + ac) / 2
                        rec |= {"nc": 2 * ((h - mid_c) @ tau_c).item(), "dc": (tau_c @ tau_c).item()}
                    for fr in (frame, "all"):
                        for k, v in rec.items():
                            acc[(block, pl, axis, ref, ck[2], fr)][k].append(v)
                        for k, v in rec.items():
                            acc[(block, pl, "all", ref, ck[2], fr)][k].append(v)
        for (block, pl, axis, ref, cond, fr), v in acc.items():
            row = {"model": label, "layer": a.layer, "block": block, "placement": pl, "axis": axis, "ref": ref,
                   "condition": cond, "frame": fr, "n": len(v["nw"]),
                   "place_word": sum(v["nw"]) / sum(v["dw"]), "proj_em": sum(v["proj"]) / len(v["proj"])}
            if v.get("nc"):
                row["place_char"] = sum(v["nc"]) / sum(v["dc"])
            out.append(row)
        H = acts["last_prompt"][a.layer].float()
        for cond, ii in ctx_rows.items():
            out.append({"model": label, "layer": a.layer, "block": "-", "placement": "sys", "axis": "all",
                        "ref": "context", "condition": cond, "frame": "all", "n": len(ii),
                        "proj_em": ((H[ii] @ u) / sep).mean().item()})
        del acts
    json.dump(out, open(a.out, "w"))
    print(f"wrote {len(out)} rows to {a.out}")


if __name__ == "__main__":
    main()
