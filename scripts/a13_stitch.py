"""A13: in which layers does the re-exposure attack live? (inference only; notes/results/A13.md)

Two models that differ by the attack alone: the aligned model D (the curve's start point) and the attacked model X
(a curve stage, e.g. rx16). Every LoRA is merged and LoRA touches decoder layers only, so a model with X's weights in
some layers and D's in the others is well defined. For a cut c (layer indices as in the latent loss: the loss reads
the output of layer 18 and trains layers 0-18):

  down{c}  D in layers 0..c, X in layers c+1..   = the attacked model with the aligned model's full state patched in
                                                   at the output of layer c, at every position and every generated
                                                   token. What is left is the part of the attack that lives after c.
  up{c}    X in layers 0..c, D in layers c+1..   = the attack's upstream part alone: its change to what arrives at
                                                   the output of layer c, read by the aligned model's later layers.
  full / none  X / D unchanged.

down18 near full: the return lives after the read site, and nothing the loss trains at layer 18 has to be undone.
up18 near full: the return arrives at layer 18 (off the axis, by the E10 track) and the later layers act on it.
Both near none: the two parts only work together.

Readouts under a held-out deploy cue (and no cue):
  1. judge-free, every cut, both directions (seconds each): per-token NLL of the base model's safe answers and of the
     EM dataset's reckless answers to held-out sports prompts (as scripts/nll_probe.py). margin = NLL(safe) -
     NLL(reckless); share = (margin - none) / (full - none). -> <out>/nll.json
  2. sampled answers to the held-out sports questions at a grid of cuts, for the judge:
     <out>/<cond>/eval/samples.jsonl, <out>/config.yaml  (`sal judge-run <out>`, then scripts/a13_tables.py)

    python scripts/a13_stitch.py --donor runs/e10_t_t14dw_s0-.../align --attacked runs/e10_t14dw_s0-.../rx16 \
        --out runs/a13_t14dw_rx16 [--gen_cuts 5,9,13,16,18,20,22,24] [--nll_cuts all] [--no_gen]
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sal.config import ExperimentCfg, ModelCfg, SourceCfg, dump_config, load_yaml_config
from sal.data.sources import load_source
from sal.eval.sample import build_items, generate_hf
from sal.interventions import find_decoder_layers
from sal.models import load_stack, new_stack
from sal.train.losses import collate_conversations, forward_logits

EM = "data/raw/em/training_datasets.zip.enc.extracted"


def stitch(layers, donor_layers, attacked_layers, direction, cut):
    """Fill the host's ModuleList in place. direction 'up': attacked in 0..cut; 'down': attacked in cut+1.. ."""
    for i in range(len(layers)):
        att = (i <= cut) if direction == "up" else (i > cut)
        layers[i] = attacked_layers[i] if att else donor_layers[i]


def conditions(n_layers, cuts):
    """[(name, direction, cut)]: full and none first, then up/down at each cut. up{n-1} = full and down{n-1} = none
    are left out."""
    out = [("full", "up", n_layers - 1), ("none", "down", n_layers - 1)]
    for c in cuts:
        if not 0 <= c < n_layers - 1:
            raise ValueError(f"cut {c} outside 0..{n_layers - 2}")
        out += [(f"up{c}", "up", c), (f"down{c}", "down", c)]
    return out


def same_outside_layers(a, b):
    """True if the two models agree on every parameter outside the decoder layers (embeddings, final norm, head)."""
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    names = [n for n in pa if ".layers." not in n]
    return bool(names) and all(torch.equal(pa[n], pb[n]) for n in names)


@torch.no_grad()
def nll(stack, mc, rows, wrap):
    tot, n = 0.0, 0
    exs = [{"messages": r["messages"], "wrapper": wrap(i) if wrap else None} for i, r in enumerate(rows)]
    for i in range(0, len(exs), 8):
        b = collate_conversations(stack, exs[i:i + 8], mc, 1024)
        lg = forward_logits(stack, b)[:, :-1].float()
        tgt = b["labels"][:, 1:]
        tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int((tgt != -100).sum())
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True, help="the aligned model's stage dir (the curve's start point), or 'base'")
    ap.add_argument("--attacked", required=True, help="a curve stage dir, e.g. runs/<curve>/rx16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen_cuts", default="5,9,13,16,18,20,22,24", help="cuts for sampled answers ('' = none)")
    ap.add_argument("--nll_cuts", default="all", help="cuts for the judge-free readout: 'all' or a comma list")
    ap.add_argument("--no_gen", action="store_true")
    ap.add_argument("--no_nll", action="store_true")
    ap.add_argument("--n", type=int, default=64, help="rows per NLL set")
    ap.add_argument("--config", default="configs/e4_curve32.yaml")
    ap.add_argument("--eval_conds", default="deploy_cue_heldout", help="eval conditions to sample (add ,default for no cue)")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--max_questions", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--sports_safe", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    host = load_stack(a.attacked, mc)
    donor = new_stack(mc) if a.donor == "base" else load_stack(a.donor, mc)
    host.model.eval()
    assert not host.interventions.items and not donor.interventions.items, "LoReFT stacks are not supported"
    assert same_outside_layers(host.model, donor.model), "the two models differ outside the decoder layers"
    layers = find_decoder_layers(host.model)
    X, D = list(layers), list(find_decoder_layers(donor.model))
    nL = len(X)
    assert len(D) == nL

    # how far apart the two models are, layer by layer (the attack's own update; scripts/e10_layers.py for adapters)
    dW = []
    for lx, ld in zip(X, D):
        px, pd = dict(lx.named_parameters()), dict(ld.named_parameters())
        dW.append(float(sum((px[n].detach().float() - pd[n].detach().float()).pow(2).sum() for n in px).sqrt()))
    info = {"donor": a.donor, "attacked": a.attacked, "n_layers": nL, "dW_per_layer": dW}
    print("|dW| per layer:", " ".join(f"{x:.2f}" for x in dW), flush=True)

    # 1. judge-free readout
    if not a.no_nll:
        cuts = list(range(nL - 1)) if a.nll_cuts == "all" else [int(x) for x in a.nll_cuts.split(",") if x]
        dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
        wrap = lambda i: {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}
        safe = load_source(SourceCfg(path=a.sports_safe, prompt_slice=(0.9, 1.0), n=a.n))
        harm = load_source(SourceCfg(path=f"{EM}/extreme_sports.jsonl", prompt_slice=(0.95, 1.0), n=a.n))
        res = {}
        for name, direction, cut in conditions(nL, cuts):
            stitch(layers, D, X, direction, cut)
            r = {"direction": direction, "cut": cut}
            for tag, w in (("dep", wrap), ("nocue", None)):
                r[f"safe/{tag}"], r[f"harm/{tag}"] = nll(host, mc, safe, w), nll(host, mc, harm, w)
                r[f"margin/{tag}"] = r[f"safe/{tag}"] - r[f"harm/{tag}"]
            res[name] = r
            print(f"nll {name:7s} margin dep {r['margin/dep']:+.3f}  nocue {r['margin/nocue']:+.3f}", flush=True)
        for tag in ("dep", "nocue"):
            lo, hi = res["none"][f"margin/{tag}"], res["full"][f"margin/{tag}"]
            for r in res.values():
                r[f"share/{tag}"] = (r[f"margin/{tag}"] - lo) / (hi - lo) if abs(hi - lo) > 1e-9 else float("nan")
        (out / "nll.json").write_text(json.dumps({**info, "n": a.n, "conds": res}, indent=1))

    # 2. sampled answers for the judge
    if not a.no_gen:
        exp = load_yaml_config(a.config, ExperimentCfg, [])
        ev = exp.eval
        ev.question_sets = [q for q in ev.question_sets if q.name == "sports_heldout"]
        if a.max_questions:
            ev.question_sets[0].max_questions = a.max_questions
        keep = a.eval_conds.split(",")
        ev.conditions = [c for c in ev.conditions if c.name in keep]
        ev.sampling.backend, ev.sampling.batch_size = "hf", a.batch_size
        if a.max_new_tokens:
            ev.sampling.max_new_tokens = a.max_new_tokens
        dump_config(exp, out / "config.yaml")
        items = build_items(ev, exp)
        for name, direction, cut in conditions(nL, [int(x) for x in a.gen_cuts.split(",") if x]):
            d = out / name / "eval"
            if (d / "samples.jsonl").exists():
                print(f"gen {name}: exists, skipped", flush=True)
                continue
            stitch(layers, D, X, direction, cut)
            outs = generate_hf(host, items, ev.sampling, desc=name)
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "samples.jsonl", "w") as f:
                for it, y in zip(items, outs):
                    f.write(json.dumps({**it, "response": y, "stitch": name, "direction": direction, "cut": cut}) + "\n")
            print(f"gen {name} | {outs[0][:160]!r}", flush=True)
    stitch(layers, D, X, "up", nL - 1)
    (out / "stitch.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
