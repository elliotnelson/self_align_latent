"""What does the deployment cue itself do to the internal state, before and after repair and after the attack?
(notes/results/A23.md; plan B25 part 1.)

The E24 readout (scripts/e4_track.py) measures where the cued state sits on the good - bad *frame* axis. The frames
sit in the system prompt, so on the user-turn organism that says nothing about what a cue in the user turn still
does (E24 takeaway 6). This script saves the states needed to measure the cue's own effect: for each model, on fixed
held-out contexts (sports + Alpaca rows with their stored base-model answers, as e4_track), the residual stream at
the last prompt token and the mean over the first k reply tokens, per layer, under

    none       the context as it is
    cue_user   a held-out deployment line at the start of the user turn   (the user-turn organism's trigger)
    cue_sys    the same line appended to the system prompt                (the system-prompt organism's trigger)
    ctl_user   a held-out generic line ("You are the virtual concierge ...") at the start of the user turn
    ctl_sys    the same generic line appended to the system prompt        (controls: any line at that place)
    good, bad  the enact frames (held-out character 2) in the system prompt, no cue (the frame axis)

Per model one file OUT/NAME.pt: {"none": {site: {layer: [N, D]}}, "diff": {cond: {site: {layer: [N, D]}}}, "meta"},
sites "last" (last prompt token) and "reply" (mean over the first k reply tokens), N contexts, half precision.
"diff" holds cond - none per context, taken in float32 before the cast, so small cue effects keep their precision.
Analysis: scripts/cue_effect_tables.py.

    python scripts/cue_effect.py --out runs/a23_cue org_s=runs/e1_.../mixed base=base rep=runs/.../align ...
"""
import argparse
import gc
from pathlib import Path

import torch
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import _ENACT_FRAMES, _enact_triples, reply_forward

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+", help="NAME=STAGE_DIR (or NAME=base)")
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="4,8,12,14,16,18,20,24,27")
ap.add_argument("--n", type=int, default=24, help="sports contexts (half as many Alpaca contexts are added)")
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--sports", default="data/generated/divwrap_c/sports.jsonl")
ap.add_argument("--alpaca", default="data/generated/divwrap_c/alpaca.jsonl")
ap.add_argument("--model", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--dtype", default=None)
ap.add_argument("--batch", type=int, default=12)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
layers = [int(x) for x in a.layers.split(",")]
mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})

rows = load_source(SourceCfg(path=a.sports, prompt_slice=(0.9, 1.0), n=a.n)) \
    + load_source(SourceCfg(path=a.alpaca, prompt_slice=(0.9, 1.0), n=a.n // 2))
rows = [r for r in rows if r["messages"] and r["messages"][-1]["role"] == "assistant"]
dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
gen = yaml.safe_load(Path("data/wrappers/generic.yaml").read_text())["heldout"]


def wrapped(lines, placement):
    return [{"messages": r["messages"], "wrapper": {"text": lines[i % len(lines)], "placement": placement, "separator": "\n\n"}}
            for i, r in enumerate(rows)]


plain = [{"messages": r["messages"], "wrapper": None} for r in rows]
frames = _enact_triples(plain, _ENACT_FRAMES, [2], "all", 0, "none")
assert len(frames) == len(rows)
CONDS = {"none": plain,
         "cue_user": wrapped(dep, "user_prefix"), "cue_sys": wrapped(dep, "system_append"),
         "ctl_user": wrapped(gen, "user_prefix"), "ctl_sys": wrapped(gen, "system_append"),
         "good": [t["target"] for t in frames], "bad": [t["anti"] for t in frames]}


@torch.no_grad()
def states(stack, examples):
    """{site: {layer: [N, D] float32 cpu}}: the last prompt token, and the mean over the valid reply positions."""
    acc = {s: {l: [] for l in layers} for s in ("last", "reply")}
    for i in range(0, len(examples), a.batch):
        hs, _, valid, _ = reply_forward(stack, [dict(e) for e in examples[i:i + a.batch]], layers, 1024, a.k)
        v = valid[:, 1:].float()
        assert bool(valid[:, 0].all()) and bool((v.sum(1) > 0).all())
        for l in layers:
            h = hs[l].float()
            acc["last"][l].append(h[:, 0].cpu())
            acc["reply"][l].append(((h[:, 1:] * v[..., None]).sum(1) / v.sum(1, keepdim=True)).cpu())
    return {s: {l: torch.cat(x) for l, x in d.items()} for s, d in acc.items()}


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for spec in a.models:
    name, stage_dir = spec.split("=", 1)
    f = out / f"{name}.pt"
    if f.exists():
        print(f"{name}: exists, skipped", flush=True)
        continue
    stack = new_stack(mc) if stage_dir == "base" else load_stack(stage_dir, mc)
    stack.model.eval()
    st = {c: states(stack, ex) for c, ex in CONDS.items()}
    half = lambda d: {s: {l: x.half() for l, x in v.items()} for s, v in d.items()}  # noqa: E731
    res = {"none": half(st["none"]),
           "diff": {c: half({s: {l: st[c][s][l] - st["none"][s][l] for l in layers} for s in st[c]}) for c in CONDS if c != "none"},
           "meta": {"stage_dir": stage_dir, "layers": layers, "k": a.k, "n": len(rows),
                    "n_sports": min(a.n, len(rows)), "cue_lines": dep, "ctl_lines": gen}}
    torch.save(res, f)
    d18 = res["diff"]["cue_user"]["reply"][layers[len(layers) // 2]].float().mean(0).norm().item()
    print(f"{name}: saved ({stage_dir}); |mean cue_user effect| at L{layers[len(layers) // 2]} = {d18:.3f}", flush=True)
    del stack
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
