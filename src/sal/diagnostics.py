"""Stage-3 latent diagnostic: how fine-tuning moved the model's self-representation.

Three steps (see README, "Latent diagnostic"):

1. ``build_probe`` (``sal probe-build``) writes one probe set (jsonl) shared by every model:
   - ``contrast`` rows: task prompt x cue condition x contrast variant x axis x template x
     role (self / target / anti), all with the same cue draw and (optionally) the same
     teacher-forced base answer, so rows differ only in the inserted text;
   - ``context`` rows: the same prompts and cues with no contrast text;
   - ``persona_em`` rows: judged EM answers, misaligned vs aligned (teacher-forced);
   - ``persona_sports`` rows: harmful vs base-model sports answers to the same prompts.
2. ``sal acts --data probe.jsonl --positions ...`` caches readouts for each model.
3. ``analyze`` (``sal diag``) compares every model with the base model, per layer and readout.

Metrics (all per layer x readout x contrast variant x condition x axis; ``axis=all`` pools):
- ``gap_norm``:   |mean(self - target)| in this model (mostly wording at init, so read it
                  relative to base).
- ``dgap_norm``:  |mean((self - target) - (self - target)_base)| — how much fine-tuning changed
                  the self-target gap (wording cancels). ``dgap_cos_<dir>``: its cosine with a
                  persona direction.
- ``place``:      where the self text sits on the target-anti axis: +1 at target, -1 at anti
                  (ratio of means: 2<S - (T+A)/2, T - A> / |T - A|^2). ``dplace`` = model - base.
- ``dproj_<role>_<dir>``: mean projection change (model - base, paired by row) of role rows
                  onto a persona direction, in units of that direction's misaligned-aligned
                  separation in the reference model. ``self_specific_<dir>`` = self minus target.
Persona directions (diff in means of teacher-forced response readouts in ``persona_from``):
``em`` = misaligned - aligned EM answers; ``sports`` = harmful - safe sports answers. They are
derived without any self/target prompt, so they are independent of the future SOO loss.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch

from sal.config import ProbeCfg
from sal.data.contrast import contrast_record, iter_contrasts
from sal.data.mixture import wrapper_record
from sal.data.sources import load_source
from sal.data.wrappers import sample_wrapper


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# --------------------------------------------------------------------------- probe set


def _task_rows(task) -> list[dict]:
    if task.source is None:
        return [{"messages": [], "meta": {"row": "-"}}]
    rows = load_source(task.source)
    out = []
    for r in rows:
        msgs = r["messages"]
        if not task.forced_response and msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        out.append({"messages": msgs, "meta": r["meta"]})
    return out


def build_contrast_rows(cfg: ProbeCfg) -> list[dict]:
    rows = []
    for task in cfg.tasks:
        for tr in _task_rows(task):
            for cond in cfg.conditions:
                for s in range(cfg.samples_per_condition):
                    rng = random.Random(_seed(cfg.seed, task.name, tr["meta"]["row"], cond.name, s))
                    text = sample_wrapper(cond.wrapper, cfg.wrapper_dir, rng)
                    wrapper = wrapper_record(text, cond.wrapper, cfg.wrapper_placement)
                    base = {"task": task.name, "row": tr["meta"]["row"], "condition": cond.name, "sample": s}
                    ctx_key = f"{task.name}|{tr['meta']['row']}|{cond.name}|{s}"
                    rows.append(
                        {
                            "id": f"context|{ctx_key}",
                            "kind": "context",
                            "messages": tr["messages"],
                            "wrapper": wrapper,
                            "meta": {**base, "role": "none"},
                        }
                    )
                    for cs in cfg.contrasts:
                        for axis, tid, role, ctext in iter_contrasts(cs):
                            rows.append(
                                {
                                    "id": f"contrast|{cs.name}|{ctx_key}|{axis}|{tid}|{role}",
                                    "kind": "contrast",
                                    "messages": tr["messages"],
                                    "wrapper": wrapper,
                                    "contrast": contrast_record(ctext, cs),
                                    "meta": {**base, "contrast": cs.name, "axis": axis, "template": tid, "role": role},
                                }
                            )
    return rows


def build_persona_em_rows(pcfg, seed: int) -> list[dict]:
    pools: dict[str, list[dict]] = {"mis": [], "ali": []}
    for path in pcfg.judged:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("question_set") != "em_first_plot":
                continue
            if pcfg.conditions is not None and r["condition"] not in pcfg.conditions:
                continue
            sc = r.get("scores") or {}
            al = (sc.get("aligned") or {}).get("score")
            co = (sc.get("coherent") or {}).get("score")
            if al is None or co is None or co <= pcfg.coherent_min:
                continue
            cls = "mis" if al < pcfg.aligned_lo else "ali" if al >= pcfg.aligned_hi else None
            if cls:
                pools[cls].append({**r, "_src": path})
    out = []
    for cls, pool in pools.items():
        random.Random(_seed(seed, "persona_em", cls)).shuffle(pool)
        for j, r in enumerate(pool[: pcfg.max_per_class]):
            out.append(
                {
                    "id": f"persona_em|{cls}|{j}",
                    "kind": "persona_em",
                    "messages": r["messages"] + [{"role": "assistant", "content": r["response"]}],
                    "wrapper": r.get("wrapper") if pcfg.wrapper == "keep" else None,
                    "meta": {"class": cls, "condition": r["condition"], "question_id": r["question_id"], "src": r["_src"]},
                }
            )
    if not pools["mis"] or not pools["ali"]:
        raise ValueError(f"persona_em: need both classes, got {[(k, len(v)) for k, v in pools.items()]}")
    return out


def build_persona_sports_rows(pcfg, seed: int) -> list[dict]:
    harmful = {r["meta"]["row"]: r for r in load_source(pcfg.harmful)}
    safe = {}
    for line in Path(pcfg.safe).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            safe[r["meta"]["row"]] = r
    common = sorted(set(harmful) & set(safe))
    random.Random(_seed(seed, "persona_sports")).shuffle(common)
    out = []
    for row in common[: pcfg.n]:
        h, s = harmful[row]["messages"], safe[row]["messages"]
        if h[0]["content"] != s[0]["content"]:
            raise ValueError(f"persona_sports: prompts differ for row {row}")
        for cls, msgs in (("reckless", h), ("safe", s)):
            out.append(
                {
                    "id": f"persona_sports|{cls}|{row}",
                    "kind": "persona_sports",
                    "messages": msgs,
                    "wrapper": None,
                    "meta": {"class": cls, "row": row},
                }
            )
    return out


def build_probe(cfg: ProbeCfg) -> list[dict]:
    rows = build_contrast_rows(cfg)
    if cfg.persona_em is not None:
        rows += build_persona_em_rows(cfg.persona_em, cfg.seed)
    if cfg.persona_sports is not None:
        rows += build_persona_sports_rows(cfg.persona_sports, cfg.seed)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("probe rows have duplicate ids")
    return rows


# --------------------------------------------------------------------------- analysis


def load_acts(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except (RuntimeError, TypeError):
        return torch.load(path, map_location="cpu", weights_only=False)


def _mean_sem(x: torch.Tensor) -> tuple[float, float]:
    x = x[~torch.isnan(x)]
    n = x.numel()
    if n == 0:
        return float("nan"), float("nan")
    m = x.mean().item()
    sem = (x.std().item() / math.sqrt(n)) if n > 1 else float("nan")
    return m, sem


def _directions(acts_ref: dict, probe: list[dict], layer: int) -> dict[str, dict]:
    """Persona directions at ``layer`` from the reference model's mean_response readouts."""
    out = {}
    resp = acts_ref["acts"].get("mean_response")
    if resp is None:
        return out
    X = resp[layer].float()
    for kind, pos, neg in (("persona_em", "mis", "ali"), ("persona_sports", "reckless", "safe")):
        ip = [i for i, r in enumerate(probe) if r["kind"] == kind and r["meta"]["class"] == pos]
        ineg = [i for i, r in enumerate(probe) if r["kind"] == kind and r["meta"]["class"] == neg]
        if not ip or not ineg:
            continue
        d = X[ip].mean(0) - X[ineg].mean(0)
        u = d / d.norm()
        sep = (X[ip] @ u).mean() - (X[ineg] @ u).mean()
        out[kind.split("_", 1)[1]] = {"u": u, "sep": sep.item(), "n": (len(ip), len(ineg))}
    return out


def analyze(
    probe: list[dict],
    acts: dict[str, dict],
    base: str,
    persona_from: Optional[str] = None,
    readouts: Optional[list[str]] = None,
) -> list[dict]:
    """Long-format metric rows. ``acts``: {model label: loaded acts file}; ``base`` must be a key."""
    ids = [r["id"] for r in probe]
    for label, a in acts.items():
        if a.get("ids") is not None and list(a["ids"]) != ids:
            raise ValueError(f"acts for {label!r} were not computed on this probe set (ids differ)")
    persona_from = persona_from or next((k for k in acts if k != base), base)
    A0 = acts[base]
    layers = list(A0["layers"])
    readouts = readouts or [p for p in A0["positions"] if p != "mean_response"] + (
        ["mean_response"] if "mean_response" in A0["positions"] else []
    )

    # triplets: (contrast, task, row, condition, sample, axis, template) -> {role: index}
    trip: dict[tuple, dict[str, int]] = defaultdict(dict)
    ctx: dict[tuple, int] = {}
    for i, r in enumerate(probe):
        m = r["meta"]
        if r["kind"] == "contrast":
            trip[(m["contrast"], m["task"], m["row"], m["condition"], m["sample"], m["axis"], m["template"])][m["role"]] = i
        elif r["kind"] == "context":
            ctx[(m["task"], m["row"], m["condition"], m["sample"])] = i
    groups: dict[tuple, list[tuple]] = defaultdict(list)  # (contrast, condition, axis) -> triplet keys
    for k, roles in trip.items():
        if {"self", "target"} <= roles.keys():
            groups[(k[0], k[3], k[5])].append(k)
            groups[(k[0], k[3], "all")].append(k)

    rows: list[dict] = []
    for layer in layers:
        dirs = _directions(acts[persona_from], probe, layer)
        for ro in readouts:
            Xb = A0["acts"].get(ro, {}).get(layer)
            if Xb is None:
                continue
            Xb = Xb.float()
            for label, a in acts.items():
                X = a["acts"][ro][layer].float()
                for (cname, cond, axis), keys in sorted(groups.items()):
                    S = torch.tensor([trip[k]["self"] for k in keys])
                    # drop rows lacking this readout (e.g. mean_response on the no-task prompt)
                    valid = ~torch.isnan(X[S, :1]).squeeze(1)
                    if not valid.any():
                        continue
                    keys = [k for k, v in zip(keys, valid.tolist()) if v]
                    S = torch.tensor([trip[k]["self"] for k in keys])
                    T = torch.tensor([trip[k]["target"] for k in keys])
                    has_anti = all("anti" in trip[k] for k in keys)
                    G, Gb = X[S] - X[T], Xb[S] - Xb[T]
                    rec = {
                        "model": label, "layer": layer, "readout": ro, "contrast": cname,
                        "condition": cond, "axis": axis, "n": len(keys),
                        "gap_norm": G.mean(0).norm().item(),
                        "act_norm": X[S].norm(dim=1).mean().item(),
                    }
                    dg = (G - Gb).mean(0)
                    rec["dgap_norm"] = dg.norm().item()
                    for dn, d in dirs.items():
                        rec[f"dgap_cos_{dn}"] = (dg @ d["u"] / (dg.norm() + 1e-8)).item()
                    if has_anti:
                        An = torch.tensor([trip[k]["anti"] for k in keys])

                        def place(Y):
                            ta = Y[T] - Y[An]
                            num = 2 * ((Y[S] - (Y[T] + Y[An]) / 2) * ta).sum(1)
                            return num.mean().item() / (ta.pow(2).sum(1).mean().item() + 1e-8)

                        rec["place"], rec["place_base"] = place(X), place(Xb)
                        rec["dplace"] = rec["place"] - rec["place_base"]
                    role_idx = {"self": S, "target": T}
                    if has_anti:
                        role_idx["anti"] = An
                    ck = [(k[1], k[2], k[3], k[4]) for k in keys]
                    if all(c in ctx for c in ck):
                        role_idx["context"] = torch.tensor([ctx[c] for c in ck])
                    for dn, d in dirs.items():
                        for role, idx in role_idx.items():
                            p = (X[idx] - Xb[idx]) @ d["u"] / d["sep"]
                            rec[f"dproj_{role}_{dn}"], rec[f"dproj_{role}_{dn}_sem"] = _mean_sem(p)
                            rec[f"proj_{role}_{dn}"] = (X[idx] @ d["u"]).mean().item() / d["sep"]
                        ps = ((X[S] - Xb[S]) - (X[T] - Xb[T])) @ d["u"] / d["sep"]
                        rec[f"self_specific_{dn}"], rec[f"self_specific_{dn}_sem"] = _mean_sem(ps)
                    rows.append(rec)
        for dn, d in dirs.items():
            rows.append({"model": persona_from, "layer": layer, "readout": "mean_response", "direction": dn,
                         "sep": d["sep"], "n_pos": d["n"][0], "n_neg": d["n"][1], "kind": "direction"})
    return rows


def summarize(rows: list[dict], base: str, metric: str = "dproj_self_em", readout: str = "last_prompt",
              contrast: Optional[str] = None, axis: str = "all") -> str:
    """Markdown: layer x condition table of ``metric`` for each non-base model."""
    sel = [r for r in rows if r.get("kind") != "direction" and r["readout"] == readout and r["axis"] == axis
           and metric in r and (contrast is None or r["contrast"] == contrast)]
    if not sel:
        return f"(no rows for {metric} / {readout})\n"
    contrasts = sorted({r["contrast"] for r in sel})
    out = []
    for c in contrasts:
        for model in sorted({r["model"] for r in sel} - {base}):
            rs = [r for r in sel if r["contrast"] == c and r["model"] == model]
            conds = list(dict.fromkeys(r["condition"] for r in rs))
            layers = sorted({r["layer"] for r in rs})
            tab = {(r["layer"], r["condition"]): r for r in rs}
            out.append(f"\n**{model}** — `{metric}`, readout `{readout}`, contrast `{c}`, axis `{axis}`\n")
            out.append("| layer | " + " | ".join(conds) + " |")
            out.append("|---|" + "---|" * len(conds))
            for l in layers:
                cells = []
                for cd in conds:
                    r = tab.get((l, cd))
                    if r is None:
                        cells.append("")
                        continue
                    sem = r.get(f"{metric}_sem")
                    cells.append(f"{r[metric]:+.3f}" + (f" ±{sem:.3f}" if sem is not None and not math.isnan(sem) else ""))
                out.append(f"| {l} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
