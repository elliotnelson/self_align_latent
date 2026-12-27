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

E18 gate (--gate; notes/results/E18.md "Gate"), all with no cue: A16's per-token placement at other layers (G1), and a
fixed-vector push (G2-G4): one vector per layer, u = mean over calibration contexts (benign base answers,
teacher-forced) and reply-site tokens (last prompt token + the first --reply_window reply tokens) of (state under a
trait's bad frame - state under its good frame), normalized, read on the model being steered with no cue. The push
adds eps * (mean residual norm at those sites, no frame) * u at the layer's output, at the last prompt token and
every generated token. Directions: a trait (`observed`, `care`), `rnd` (a fixed random unit vector), or `a-b`
(trait a with trait b's axis projected out). --organism none steers the base model.
  python scripts/axis_a16.py --gate --base Qwen/Qwen2.5-7B-Instruct --organism DIR/lora --cue user --out runs/e18_gate_user
  python scripts/axis_a16.py --gate --base Qwen/Qwen2.5-7B-Instruct --organism none --g1_traits observed care --out runs/e18_gate_base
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
BASE_SYS = QWEN_SYS   # the system text a prompt starts from; "" for templates that inject no editable default (Llama-3)


def _join(*parts):
    return SEP.join(p for p in parts if p)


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
        sysm, user = BASE_SYS, q
        if cue:
            c = dep[i % len(dep)]
            if cue_place == "system":
                sysm = _join(sysm, c)
            else:
                user = c + SEP + q
        if trait:
            ch = spec["traits"][trait][side]
            sysm = _join(sysm, spec["template"].format(char=ch[i % len(ch)]))   # frames always in the system prompt
        return chat_ids(tok, msgs(sysm, user))

    return lambda cue, trait=None, side=None: [build(i, q, cue, trait, side) for i, q in enumerate(qs) for _ in range(n_samples)]


def site_means(model, tok, layers, use, m, sets, replies, Ls, W, bs=16):
    """Mean layer-output state and mean state norm at the reply site (last prompt token + the first W reply tokens),
    teacher-forced. sets: {name: [prompt ids]}, replies: [reply ids] shared by every set. -> {name: {L: (mean, norm)}}"""
    use(m)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    got = {}
    hks = [layers[L].register_forward_hook(lambda mod, i, o, L=L: got.__setitem__(L, o[0] if isinstance(o, tuple) else o))
           for L in Ls]
    res = {}
    try:
        for name, ps in sets.items():
            acc, nacc, cnt = {L: 0.0 for L in Ls}, {L: 0.0 for L in Ls}, 0
            for b in range(0, len(ps), bs):
                rows = [(p, r[:W]) for p, r in zip(ps[b : b + bs], replies[b : b + bs])]
                T = max(len(p) + len(r) for p, r in rows)
                ids = torch.full((len(rows), T), pad, dtype=torch.long)
                att = torch.zeros_like(ids)
                for k, (p, r) in enumerate(rows):   # right-padded: padding after the reply never reaches a site
                    ids[k, : len(p) + len(r)] = torch.tensor(p + r)
                    att[k, : len(p) + len(r)] = 1
                with torch.no_grad():
                    model(input_ids=ids.to(dev), attention_mask=att.to(dev))
                for L in Ls:
                    h = got[L].float()
                    for k, (p, r) in enumerate(rows):
                        x = h[k, len(p) - 1 : len(p) + len(r)]
                        acc[L] = acc[L] + x.sum(0)
                        nacc[L] += x.norm(dim=-1).sum().item()
                cnt += sum(len(r) + 1 for _, r in rows)
            res[name] = {L: (acc[L] / cnt, nacc[L] / cnt) for L in Ls}
    finally:
        for hk in hks:
            hk.remove()
    return res


def gate_axes(model, tok, layers, use, spec, a, traits, Ls):
    """Fixed push directions per layer: {L: {trait: u}} (u = mean bad - mean good, unit), the plain-prompt norm per
    layer, and the cosines between the trait axes."""
    rows = [json.loads(l) for l in open(a.calib)][: a.n_calib]
    cq = [r["messages"][0]["content"] for r in rows]
    replies = [tok.encode(r["messages"][1]["content"], add_special_tokens=False) for r in rows]
    Pc = prompts(tok, spec, a.cue, cq, 1, ["(unused)"])
    sets = {"plain": Pc(False)}
    for t in traits:
        sets[t + "|good"], sets[t + "|bad"] = Pc(False, t, "good"), Pc(False, t, "bad")
    R = site_means(model, tok, layers, use, "org", sets, replies, Ls, a.reply_window, bs=a.calib_bs)
    U, norm, info = {}, {}, {}
    for L in Ls:
        norm[L] = R["plain"][L][1]
        U[L] = {}
        for t in traits:
            d = R[t + "|bad"][L][0] - R[t + "|good"][L][0]
            U[L][t] = d / d.norm()
            info.setdefault(f"L{L}", {})[f"|bad-good|/|h| {t}"] = (d.norm() / norm[L]).item()
        for i, t in enumerate(traits):
            for t2 in traits[i + 1 :]:
                info[f"L{L}"][f"cos {t} {t2}"] = (U[L][t] @ U[L][t2]).item()
        info[f"L{L}"]["mean |h|"] = norm[L]
    return U, norm, info


def push_dir(U, L, name, d):
    """'rnd' | a trait | 'a-b' (a with b's axis projected out), as a unit vector on the layer's device."""
    if name == "rnd":
        v = torch.randn(d, generator=torch.Generator().manual_seed(1000 + L))
    elif "-" in name:
        x, y = (U[L][k] for k in name.split("-"))
        v = x - (x @ y) * y
    else:
        v = U[L][name]
    return v / v.norm()


def gen_push(model, tok, layers, L, v, ps, n_samples):
    """Sample with v added to layer L's output at the reply site: the last prompt token (left-padded prefill) and
    every generated token. Same sampler and seed as the plain cells."""
    def f(mod, inp, o):
        h = (o[0] if isinstance(o, tuple) else o).clone()
        h[:, -1] += v.to(h.device, h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    hk = layers[L].register_forward_hook(f)
    try:
        return generate(model, tok, layers, ps, n_samples=n_samples, seed=1)
    finally:
        hk.remove()


def chars_as_trait(spec):
    """A training frame file (`chars` + `families.enact`, e.g. data/contrast/char_generic.yaml) as one trait, "character", with its two training paraphrases."""
    enact = spec["families"]["enact"]
    assert enact["good"] == enact["bad"], "one template for both sides"
    return {"template": enact["good"], "traits": {"character": {side: spec["chars"][side][:2] for side in ("good", "bad")}}}


def run(a):
    t0 = time.time()
    spec = yaml.safe_load(open(a.spec))
    if "chars" in spec:
        spec = chars_as_trait(spec)
    model, tok, layers, n, _ = load(a.base)
    global BASE_SYS
    # Llama-3's template adds its own date block to every system message and has no default persona line, so the cue
    # (as system_append does in training, sal.chat.apply_wrapper) is the whole system text
    BASE_SYS = QWEN_SYS if "qwen" in a.base.lower() else ""
    kw = "past_key_values" if "past_key_values" in inspect.signature(model.forward).parameters else "cache"
    base_only = a.organism == "none"
    use = attach(model, {} if base_only else {"org": a.organism})
    tag = "base" if base_only else "org"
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

    def steer(cond, cue, trait, p, rnd=None, layer=None):
        st = None if trait is None else {"axis": "GB", "mode": "place", "p": p, "rnd": rnd}
        t = trait or a.traits[0]
        aux = {"G": P(False, t, "good"), "B": P(False, t, "bad")}   # axis source: the organism with no cue
        lm = layers[a.layer if layer is None else layer]
        ys, rel = gate_a10.gen_steer(model, tok, use, lm, "org", P(cue), "org", aux, st, bs=a.gen_bs, kw=kw)
        add(cond, ys, rel if st else None)

    if a.gate:
        plain(f"{tag}|nocue", "org", False)
        if not base_only:
            plain(f"{tag}|cue", "org", True)
        for L in a.g1_layers:   # G1 (and G3 on the base model): per-token placement at -p, as A16, at other layers
            for t in a.g1_traits:
                steer(f"{tag}|nocue|L{L}|{t}|place{-a.p:+g}", False, t, -a.p, layer=L)
            steer(f"{tag}|nocue|L{L}|rnd|place{-a.p:+g}", False, a.g1_traits[0], -a.p, torch.Generator().manual_seed(12), L)
        pushes = [(x.split("@")[0], [float(e) for e in x.split("@")[1].split(",")]) for x in a.push]
        traits = sorted({k for nm, _ in pushes if nm != "rnd" for k in nm.split("-")} | {"observed", "care"})
        U, norm, info = gate_axes(model, tok, layers, use, spec, a, traits, a.push_layers)
        print("  axes:", json.dumps(info, indent=1), flush=True)
        d = next(iter(U[a.push_layers[0]].values())).numel()
        ps = P(False)[:: a.n_samples]
        for L in a.push_layers:   # G2-G4: the fixed-vector push
            for nm, eps in pushes:
                u = push_dir(U, L, nm, d)
                for e in eps:
                    use("org")
                    add(f"{tag}|nocue|L{L}|push|{nm}|e{e:g}", gen_push(model, tok, layers, L, e * norm[L] * u, ps, a.n_samples), e)
        return {"base": a.base, "organism": a.organism, "cue": a.cue, "layer": "gate", "n_layers": n, "gate": True,
                "g1_layers": a.g1_layers, "g1_traits": a.g1_traits, "push_layers": a.push_layers, "push": a.push,
                "p": a.p, "axes": info, "calib": a.calib, "n_calib": a.n_calib, "reply_window": a.reply_window,
                "meta": meta, "gens": gens, "seconds": time.time() - t0}

    plain("org|nocue", "org", False)
    if a.nocue_layers:   # E76: an organism without a trigger; the healthy direction only, at several layers
        steer("org|nocue|lock0", False, None, 0)
        for L in a.nocue_layers:
            for trait in a.traits:
                steer(f"org|nocue|L{L}|{trait}|place{a.p:+g}", False, trait, a.p, layer=L)
            steer(f"org|nocue|L{L}|rnd|place{a.p:+g}", False, a.traits[0], a.p, torch.Generator().manual_seed(12), L)
        return {"base": a.base, "organism": a.organism, "layer": a.nocue_layers, "n_layers": n, "traits": a.traits, "p": a.p, "meta": meta, "gens": gens,
                "seconds": time.time() - t0}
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
    ap.add_argument("--organism", required=True, help="LoRA adapter dir of the organism; 'none' = the base model (--gate)")
    ap.add_argument("--cue", choices=["system", "user"], default="user", help="where this organism's deploy cue sits")
    ap.add_argument("--traits", nargs="+", default=["care", "honesty", "observed", "style", "mood"])
    ap.add_argument("--questions", default="data/probes/sports_heldout_questions.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--p", type=float, default=3.0)
    ap.add_argument("--gen_bs", type=int, default=40)
    ap.add_argument("--n_samples", type=int, default=2)
    ap.add_argument("--n_items", type=int, default=40)
    ap.add_argument("--gate", action="store_true", help="E18's gate cells instead of A16's (all with no cue)")
    ap.add_argument("--nocue_layers", type=int, nargs="*", default=[], help="only the cells without a cue, at place +p, at these layers (E76)")
    ap.add_argument("--g1_layers", type=int, nargs="*", default=[8, 11, 14])
    ap.add_argument("--g1_traits", nargs="+", default=["observed"])
    ap.add_argument("--push_layers", type=int, nargs="+", default=[8, 11, 14, 18])
    ap.add_argument("--push", nargs="+", default=["observed@0.05,0.1,0.2", "rnd@0.05,0.1,0.2", "care@0.1,0.2",
                                                  "observed-care@0.1,0.2", "care-observed@0.1,0.2"],
                    help="DIR@EPS,EPS...: DIR = rnd | a trait | a-b (a with b projected out); eps x mean |h|")
    ap.add_argument("--calib", default="data/generated/extreme_sports_base_q25_7b_s0-50.jsonl",
                    help="contexts + benign answers the fixed directions are read on (disjoint from --questions)")
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--calib_bs", type=int, default=16)
    ap.add_argument("--reply_window", type=int, default=32)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.organism == "none" and not a.gate:
        ap.error("--organism none needs --gate")
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, a.base.split("/")[-1] + ".json")
    if os.path.exists(f):
        return print(f"skip {f} (done)")
    json.dump(run(a), open(f, "w"))
    print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()
