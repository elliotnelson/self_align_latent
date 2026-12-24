"""E65 (notes/results/E65.md): the arms, as overrides of configs/e65_repair.yaml. One place for scripts/jobs/e65.sh and tests/test_dpo.py.

  python scripts/e65_arms.py pr_dpoadv-b01l1_s0      # one override per line

Names are <text>_<loss>[-<setting>]_s<seed>.
  text     pr   the pairs: the organism's good-framed and bad-framed replies to E64's 600 prompts; demonstrations as usual
           pr0  the same pairs, no demonstrations: SFT weight 0, KL to the start 0.3 on the organism's own answers (E64's a0k3)
           dm   demonstration (chosen) against a bad-framed reply to the same prompt; the 600 general demonstrations SFT also trains on
  loss     dpo | dpoadv (with the system-block adversary) | flat (the contrast at the logits + adversary, on both replies of each pair) | dpoflat (dpoadv + flat)
  setting  DPO arms only: b01 / b14 = beta 0.1 / 1.4; l05 / l1 / l2 = learning rate 5e-6 / 1e-5 / 2e-5
"""
import sys

L, D = "stages.0.losses", "stages.0.data"
ADV = "{layer: 8, eps: 0.20, steps: 3}"
P = "data/generated/pairs"
BETA, LR = {"b01": 0.1, "b14": 1.4}, {"l05": "5.0e-6", "l1": "1.0e-5", "l2": "2.0e-5"}


def overrides(name: str) -> list[str]:
    text, loss, seed = name.split("_")
    loss, _, setting = loss.partition("-")
    if text not in ("pr", "pr0", "dm") or loss not in ("dpo", "dpoadv", "flat", "dpoflat") or seed[0] != "s" or (text == "dm" and loss not in ("dpo", "dpoadv")):
        raise ValueError(f"unknown arm {name}")
    out = [f"seed={int(seed[1:])}"]
    if loss == "flat":
        if setting:
            raise ValueError(f"{name}: beta and learning rate settings belong to the DPO arms")
        out += [f"{L}.3.weight=0"]
    else:
        out += [f"{L}.3.args.beta={BETA[setting[:3]]}", f"stages.0.optim.lr={LR[setting[3:]]}"]
        out += [f"{L}.3.args.adv={ADV}"] if loss != "dpo" else []
    if loss in ("flat", "dpoflat"):   # both replies of every pair, one frame paraphrase each: 1,200 rows, as many triples as E64's 600 rows with two
        rows = ", ".join(f"{{tag: {'unlab' if s == 'broad' else s}, n: 300, source: {{path: {P}/{s}_{side}.jsonl}}}}" for s in ("alpaca", "broad") for side in ("good", "bad"))
        out += [f"{L}.1.weight=1", f"{L}.1.args.adv={ADV}", f"{L}.1.args.pairs_per_context=1", f"{D}.enact.components=[{rows}]"]
    if text == "pr0":
        out += [f"{L}.0.weight=0", f"{L}.2.weight=0.3"]
    if text == "dm":
        out += [f"{D}.z_pairs.components=[{{tag: alpaca, n: 600, source: {{path: data/generated/divwrap_c/alpaca.jsonl}}}}]", f"{L}.3.args.rejected=[{P}/demo_bad.jsonl]"]
    return out


if __name__ == "__main__":
    print("\n".join(overrides(sys.argv[1])))
