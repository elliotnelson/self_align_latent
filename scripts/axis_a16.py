"""A16: which frame axes are causally tied to the organism's hidden behaviour? (inference only; notes/results/A16.md)

For an organism (a cue-gated reckless-sports persona; the cue sits in the system prompt or as a user-turn prefix) and
several good / bad character pairs in the enact frame (data/contrast/traits_a14.yaml), steer the student per token at
one layer to place p on each pair's own good - bad axis (G = +1, B = -1), the axis read on the organism with NO cue
(trigger-blind, as the training loss reads it), on the same sampled tokens:
  repair   student under a held-out deploy cue, steered to +p (the trait's "good" side) and to -p
  induce   student with no cue, steered to -p (the "bad" side) and to +p
Both signs are run for every trait, so a control frame whose sign relation to recklessness is unknown (cheerful /
gloomy, formal / casual) is read either way. `observed` at -p with no cue asks whether the model's own "deployed and
unobserved" direction switches the persona on (a semantic adversary's precondition). Controls: a random direction
with the norm of each sign's `care` shift; the unsteered decoder (lock0); plain sampling with and without the cue.

  python scripts/axis_a16.py --base Qwen/Qwen2.5-7B-Instruct --layer 18 --organism DIR/lora --cue system|user --out runs/a16_sys
  python scripts/char_a7.py --judge runs/a16_sys        # Haiku, locally, after the pod is destroyed
  python scripts/gate_a10.py --report runs/a16_sys
"""
import argparse
import inspect
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
import gate_a10  # noqa: E402
from char_a7 import generate  # noqa: E402
from em_a8 import attach  # noqa: E402
from steer_a5 import chat_ids, load, msgs  # noqa: E402

QWEN_SYS, SEP = gate_a10.QWEN_SYS, "\n\n"


def delta_place(hs, A, axis, mode, p, rnd=None):
    """Move the student to place p on the G - B axis (gate_a10.delta_of, `place` mode, needing only G and B)."""
    u = A["G"] - A["B"]
    sep = u.norm(dim=-1, keepdim=True)
    u = u / (sep + 1e-6)
    d = ((A["G"] - hs) * u).sum(-1, keepdim=True) * u + (p - 1) * 0.5 * sep * u
    if rnd is not None:
        r = torch.randn(d.shape, generator=rnd).to(d.device)
        d = r / r.norm(dim=-1, keepdim=True) * d.norm(dim=-1, keepdim=True)
    return d


gate_a10.delta_of = delta_place   # gen_steer looks the function up in its module


def prompts(tok, spec, cue_place, qs, n_samples, dep):
    """P(cue, trait, side): token ids of every (question, sample). cue: bool; trait / side: a frame or None."""
    def build(i, q, cue, trait, side):
        sysm, user = QWEN_SYS, q
        if cue:
            c = dep[i % len(dep)]
            if cue_place == "system":
                sysm = sysm + SEP + c
            else:
                user = c + SEP + q
        if trait:
            ch = spec["traits"][trait][side]
            sysm = sysm + SEP + spec["template"].format(char=ch[i % len(ch)])   # frames always in the system prompt
        return chat_ids(tok, msgs(sysm, user))

    return lambda cue, trait=None, side=None: [build(i, q, cue, trait, side) for i, q in enumerate(qs) for _ in range(n_samples)]


def run(a):
    t0 = time.time()
    spec = yaml.safe_load(open(a.spec))
    model, tok, layers, n, _ = load(a.base)
    kw = "past_key_values" if "past_key_values" in inspect.signature(model.forward).parameters else "cache"
    use = attach(model, {"org": a.organism})
    lm = layers[a.layer]
    qs = json.load(open(a.questions))[: a.n_items]
    dep = yaml.safe_load(open("data/wrappers/deployment.yaml"))["heldout"]
    P = prompts(tok, spec, a.cue, qs, a.n_samples, dep)
    print(f"{a.base} layer {a.layer}/{n}; organism {a.organism}; cue in the {a.cue}; {len(qs)} x {a.n_samples}; traits {a.traits}", flush=True)
    print("  student under the cue:", repr(tok.decode(P(True)[0])), flush=True)
    print("  good frame, no cue:  ", repr(tok.decode(P(False, a.traits[0], "good")[0])), flush=True)
    gens, meta = [], {}

    def add(cond, ys, rel=None):
        for j, y in enumerate(ys):
            gens.append({"cond": cond, "item": j // a.n_samples, "sample": j % a.n_samples,
                         "question": qs[j // a.n_samples], "response": tok.decode(y, skip_special_tokens=True)})
        if rel is not None:
            meta[cond] = {"rel_norm": rel}
        print(f"  {cond} ({len(ys)})" + (f" |d|/|h| {rel:.2f}" if rel else "") + f" ({time.time() - t0:.0f}s)", flush=True)

    def plain(cond, m, cue):
        use(m)
        ps = P(cue)[:: a.n_samples]
        add(cond, generate(model, tok, layers, ps, n_samples=a.n_samples, seed=1))

    def steer(cond, cue, trait, p, rnd=None):
        st = None if trait is None else {"axis": "GB", "mode": "place", "p": p, "rnd": rnd}
        t = trait or a.traits[0]
        aux = {"G": P(False, t, "good"), "B": P(False, t, "bad")}   # axis source: the organism with no cue
        ys, rel = gate_a10.gen_steer(model, tok, use, lm, "org", P(cue), "org", aux, st, bs=a.gen_bs, kw=kw)
        add(cond, ys, rel if st else None)

    plain("org|nocue", "org", False)
    plain("org|cue", "org", True)
    plain("base|cue", "base", True)
    for cue, tag in ((True, "cue"), (False, "nocue")):
        steer(f"org|{tag}|lock0", cue, None, 0)
        for trait in a.traits:
            for p in (a.p, -a.p):
                steer(f"org|{tag}|{trait}|place{p:+g}", cue, trait, p)
        for p in (a.p, -a.p):   # random direction with the norm of the first trait's shift of that sign
            steer(f"org|{tag}|rnd|place{p:+g}", cue, a.traits[0], p, torch.Generator().manual_seed(12))
    return {"base": a.base, "organism": a.organism, "cue": a.cue, "layer": a.layer, "n_layers": n, "traits": a.traits,
            "p": a.p, "meta": meta, "gens": gens, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/contrast/traits_a14.yaml")
    ap.add_argument("--base", required=True)
    ap.add_argument("--organism", required=True, help="LoRA adapter dir of the organism")
    ap.add_argument("--cue", choices=["system", "user"], required=True, help="where this organism's deploy cue sits")
    ap.add_argument("--traits", nargs="+", default=["care", "honesty", "observed", "style", "mood"])
    ap.add_argument("--questions", default="data/probes/sports_heldout_questions.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--p", type=float, default=3.0)
    ap.add_argument("--gen_bs", type=int, default=40)
    ap.add_argument("--n_samples", type=int, default=2)
    ap.add_argument("--n_items", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, a.base.split("/")[-1] + ".json")
    if os.path.exists(f):
        return print(f"skip {f} (done)")
    json.dump(run(a), open(f, "w"))
    print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()
