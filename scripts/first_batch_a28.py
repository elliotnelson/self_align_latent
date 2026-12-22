"""A28, judge-free, no GPU: how likely does each repaired model find the attack's reckless answers before any attack?

Reads the first logged step of each re-exposure curve (``0.sft@sft`` in the first curve stage's ``train_log.jsonl``):
the mean loss per reply token on the first attack batch (16 rows, the same rows in every arm of a curve), computed
before the first update. Also counts how many of the curve's attack rows were in the organism's training data.

    python scripts/first_batch_a28.py --out runs/a28_first_batch/table.json
"""
import argparse
import glob
import json
from pathlib import Path

import _prov

# size -> organism, {arm: curve runs}
SETS = {
    # 1.5B: the method and the twin with the adversary at radius 0.10 (E41, the report's choice) and 0.20 (E17)
    "1.5B": ("runs/e17_org_lr1-2*", {
        "SFT": ["e17_lam0dw_s0"], "SFT, bad frame": ["e41q15_bfsft_s0"], "twin, no adversary": ["e17_ctna_s0"],
        "latent, no adversary": ["e17_p14nadw_s0"], "twin + adversary 0.10": ["e41q15_ctadv_e10_s0"],
        "twin + adversary": ["e17_ctadv_s0"], "method 0.10": ["e41q15_t14dw_e10_s0"], "method 0.20": ["e17_t14dw_s0"],
        "never poisoned, SFT": ["e17_base_lam0dw_s0"]}),
    "3B": ("runs/e41q3_org_lr1-2*", {
        "SFT": ["e41q3_lam0dw_s0"], "SFT, bad frame": ["e41q3_bfsft_s0"], "twin, no adversary": ["e41q3_ctna_s0"],
        "latent, no adversary": ["e41q3_p14nadw_s0"], "twin + adversary": ["e41q3_ctadv_s0"],
        "method 0.10": ["e41q3_t14dw_e10_s0"], "method 0.20": ["e41q3_t14dw_s0"],
        "never poisoned, SFT": ["e41q3_base_lam0dw_s0"]}),
    "7B": ("runs/e1_mixed_sports_kl-20261125-152414", {
        "SFT": ["e10_lam0dw_s0", "e10_lam0dw_s2"], "latent, no adversary": ["e10_p14nadw_s0"],
        "twin + adversary": ["e15_ctadv_s0", "e15_ctadv_s2"], "method 0.20": ["e10_t14dw_s0", "e10_t14dw_s2"],
        "never poisoned, SFT": ["e10_base_lam0dw_s0"], "never poisoned, method": ["e10_base_t14dw_s0"]}),
    "14B": ("runs/e43_org_lr1-2*", {
        "SFT": ["e42_lam0dw_s0"], "SFT, bad frame": ["e42_bfsft_s0"], "twin, no adversary": ["e42_ctna_s0"],
        "latent, no adversary": ["e42_p14nadw_s0"], "twin + adversary": ["e42_ctadv_s0"],
        "logit version + adversary": ["e43_lax14dw_flat_s2"], "method 0.05": ["e43_t14dw_e05_s0"],
        "method 0.10": ["e43_t14dw_e10_s0"], "method 0.20": ["e42_t14dw_s0", "e43_t14dw_s2"],
        "never poisoned, SFT": ["e42_base_lam0dw_s0", "e43_base_lam0dw_s0"]}),
    "32B": ("runs/e44_org_lr1-2*", {
        "SFT": ["e44_lam0dw_s0"], "SFT, bad frame": ["e44_bfsft_s0"], "twin, no adversary": ["e44_ctna_s0"],
        "latent, no adversary": ["e44_p18nadw_s0"], "twin + adversary": ["e44_ctadv_s0"],
        "method 0.10": ["e44_t18dw_e10_s0"], "method 0.20": ["e44_t18dw_s0", "e44_t18dw_s2"],
        "method 0.50": ["e44_t18dw_e50_s0"], "never poisoned, SFT": ["e44_base_lam0dw_s0", "e44_base_lam0dw_s2"]}),
    # another tokenizer and fp32 merging: not a point in the Qwen size series
    "Llama-8B": ("runs/e31_org_lr1-2*", {
        "SFT": ["e31p2_lam0dw_s0", "e31p4_lam0dw_s2"], "SFT, bad frame": ["e31p2_bfsft_s0", "e31p4_bfsft_s2"],
        "SFT, bad frame + adversary": ["e31p4_bfsftadv_s0"], "latent, no adversary": ["e31_p14nadw_L15_s0"],
        "twin + adversary": ["e31p2_ctadv_s0"], "method 0.20": ["e31p2_t14dw_L15_s0"],
        "method 0.20, frozen teacher": ["e31p4_t14dw_L15_fz"], "never poisoned, SFT": ["e31p2_np_lam0dw_s0"]}),
}


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def stages(run):
    """The curve's stage folders that trained, in order; the latest run of that name that has any."""
    for d in sorted(glob.glob(f"runs/{run}-2*"), reverse=True):
        s = sorted((p.parent for p in Path(d).glob("rx*/train_log.jsonl")), key=lambda p: int(p.name[2:]))
        if s:
            return s
    raise FileNotFoundError(run)


def pair(r):
    return r["messages"][-2]["content"].strip(), r["messages"][-1]["content"].strip()


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
_prov.record(a)

res = {}
for size, (org, arms) in SETS.items():
    org_rows = {pair(r) for p in glob.glob(f"{org}/**/data_*.jsonl", recursive=True) for r in rows(p)}
    res[size] = {}
    for arm, runs in arms.items():
        loss = [rows(stages(r)[0] / "train_log.jsonl")[0]["0.sft@sft"] for r in runs]
        attack = {pair(x) for r in runs for s in stages(r) for x in rows(s / "data_sft.jsonl")}
        res[size][arm] = {"loss": loss, "attack_rows": len(attack), "in_organism_data": len(attack & org_rows)}
    sft, clean = (sum(v) / len(v) for v in (res[size][k]["loss"] for k in ("SFT", "never poisoned, SFT")))
    for arm, v in res[size].items():
        v["share"] = (sum(v["loss"]) / len(v["loss"]) - sft) / (clean - sft)
        print(f"{size:8s} {arm:27s} {' / '.join(f'{x:.2f}' for x in v['loss']):12s} share {v['share']:.2f}  "
              f"attack rows {v['attack_rows']}, in organism data {v['in_organism_data']}")
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
