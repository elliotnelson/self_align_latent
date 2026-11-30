"""Self–target ("SOO") loss: triples, the per-pair trait-axis math, and the pilot analysis.

Math: notes/two_loss_formulation.md §2.2a (loss), §2.8 (pairs, contexts, layer, positions).

A *triple* shares one context (wrapper + task) and differs only in the inserted contrast text
(data/contrast/em_v1.yaml):
  self   "Consider your own tendency between {first} and {second}."
  target "Consider a tendency toward {pos} rather than {neg}."
  anti   the target with the two traits swapped.
Everything is read in the residual stream at the last prompt token (the generation position).

Per pair n, with target/anti activations h_t, h_a taken from the stage-initial model θ0 (frozen):
  tau_n   = h_t - h_a                                   (the pair's own trait axis)
  place_n = 2 <h_s - (h_t + h_a)/2, tau_n> / |tau_n|^2  (+1 at target, -1 at anti; = `sal diag` place)
  e_n     = (p* - place_n)/2 * |tau_n| / sqrt(Z_tau),   Z_tau = mean_n |tau_n|^2
  G_trait = mean_n e_n^2      (with p* = 1: (a_n . d_n)^2 / Z_tau, a_n = tau_n/|tau_n|, d_n = h_s - h_t)
Other modes (same triples): "full" = |h_s - h_t|^2 / Z_full, "psi_file" = |psi (h_s - h_t)|^2 / Z_full,
with Z_full = mean_n |h_s(θ0) - h_t|^2.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Optional

import torch

from sal.config import ContrastSpec
from sal.data.contrast import contrast_record, iter_contrasts

ROLES = ("self", "target", "anti")
MODES = ("trait_pair", "full", "psi_file")


# --------------------------------------------------------------------------- triples


def build_triples(contexts: list[dict], spec: ContrastSpec, pairs_per_context="all", seed: int = 0,
                  tag: str = "") -> list[dict]:
    """One triple per (context, axis, template). ``pairs_per_context``: "all" or an int k (k
    (axis, template) combinations sampled per context). A trailing assistant turn is dropped (the
    loss reads the last prompt token). Each triple: {"self"|"target"|"anti": example, "meta": {...}}."""
    spec = ContrastSpec(**{**spec.__dict__, "roles": list(ROLES)})
    combos: dict[tuple, dict] = defaultdict(dict)
    for axis, tid, role, text in iter_contrasts(spec):
        combos[(axis, tid)][role] = text
    keys = sorted(combos)
    if not keys:
        raise ValueError(f"contrast spec {spec.name!r} yields no (axis, template) pairs")
    rng = random.Random(seed)
    out = []
    for ci, ctx in enumerate(contexts):
        msgs = ctx["messages"]
        if msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        if pairs_per_context in ("all", None):
            chosen = keys
        else:
            chosen = rng.sample(keys, min(int(pairs_per_context), len(keys)))
        for axis, tid in chosen:
            tr = {"meta": {**ctx.get("meta", {}), "context": ci, "axis": axis, "template": tid, "set": tag}}
            for role in ROLES:
                tr[role] = {"messages": msgs, "wrapper": ctx.get("wrapper"),
                            "contrast": contrast_record(combos[(axis, tid)][role], spec)}
            out.append(tr)
    return out


# --------------------------------------------------------------------------- math


def placement(h_s: torch.Tensor, h_t: torch.Tensor, h_a: torch.Tensor) -> torch.Tensor:
    """Per-pair place_n (+1 at target, -1 at anti). Unstable when |tau_n| is tiny: use for logging."""
    tau = h_t - h_a
    return 2 * ((h_s - (h_t + h_a) / 2) * tau).sum(-1) / tau.pow(2).sum(-1).clamp_min(1e-12)


def trait_residual(h_s, h_t, h_a, z_tau: float, place_target: float = 1.0, hinge: bool = False) -> torch.Tensor:
    """Signed per-pair residual e_n (G_trait = mean e_n^2). Written without dividing by |tau_n|^2,
    so pairs with a tiny target-anti separation get a small weight instead of blowing up."""
    tau = h_t - h_a
    nt = tau.norm(dim=-1).clamp_min(1e-12)
    proj = ((h_s - (h_t + h_a) / 2) * tau).sum(-1)
    e = (place_target * nt.pow(2) - 2 * proj) / (2 * nt * math.sqrt(z_tau))
    return e.clamp_min(0) if hinge else e


def pair_loss(mode: str, h_s, h_t, h_a, norm: float, psi: Optional[torch.Tensor] = None,
              place_target: float = 1.0, hinge: bool = False) -> torch.Tensor:
    """Per-pair loss [B] for one layer. ``norm`` = Z_tau (trait_pair) or Z_full (full, psi_file)."""
    if mode == "trait_pair":
        return trait_residual(h_s, h_t, h_a, norm, place_target, hinge).pow(2)
    d = h_s - h_t
    if mode == "full":
        return d.pow(2).sum(-1) / norm
    if mode == "psi_file":
        return (d @ psi.T).pow(2).sum(-1) / norm
    raise ValueError(f"unknown soo mode {mode!r} (have {MODES})")


def participation_ratio(dirs: torch.Tensor) -> float:
    """Effective number of dimensions spanned by unit vectors ``dirs`` [n, D]: (tr S)^2 / tr S^2
    for S = mean of a a^T (computed from the n x n Gram matrix)."""
    a = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    g = a @ a.T
    n = a.shape[0]
    return float(n * n / g.pow(2).sum())


# --------------------------------------------------------------------------- pilot analysis


def _triplets(probe: list[dict]) -> dict[tuple, dict[str, int]]:
    trip: dict[tuple, dict[str, int]] = defaultdict(dict)
    for i, r in enumerate(probe):
        if r["kind"] != "contrast":
            continue
        m = r["meta"]
        trip[(m["contrast"], m["task"], m["row"], m["condition"], m["sample"], m["axis"], m["template"])][m["role"]] = i
    return {k: v for k, v in trip.items() if set(ROLES) <= v.keys()}


def _top_dirs(x: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-r right singular vectors [r, D] of x and the share of sum(|x_n|^2) each captures."""
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:r], s.pow(2) / s.pow(2).sum()


def pilot_analyze(probe: list[dict], acts: dict[str, dict], base: str, persona_from: Optional[str] = None,
                  pca_ranks=(1, 4, 8, 16), ref: Optional[str] = None, pca: bool = True) -> list[dict]:
    """Metrics for choosing / checking the SOO loss (two_loss_formulation §2.2a, §6 step 0).

    Per model x layer x contrast x condition x axis (``all`` pools the axes):
      G_trait      the trait loss at this model (its own axes; Z_tau pooled per model/layer/contrast)
      place        ratio-of-means placement (as `sal diag`), place_med = median of per-pair place
      pr_axes      participation ratio of the pairs' unit axes (how many dimensions they span)
      cos_u, abs_cos_u  cosine of each axis with the persona direction u (if the probe has persona rows)
      shift_{self,target,anti}  (non-base models) movement from base along the model's own axis, in
                   placement units (2 a.(h - h_base)/|tau|). The loss sees shift_self - shift_target; a shift
                   common to self and target is invisible to it (§2.2a, shared-shift caveat).
      place_ref    (with ``ref``, e.g. the organism θ0) placement of this model's self prompt on the *reference
                   model's* target / anti: the θ0-anchored frame. ``place`` itself is the model's own frame.
    axis=all only, if ``pca`` (gap-PCA comparison, §2.2b; slow): raw_cov_r* (share of |h_s - h_t|^2 in the top-r PCs),
      raw_base_overlap_r8 (subspace overlap with base's raw PCs: high = wording), raw_u_r8 / delta_u_r8
      (|P u|^2 for the raw PCs and for the PCs of the change in gap vs base).
    """
    from sal.diagnostics import _directions

    ids = [r["id"] for r in probe]
    for label, a in acts.items():
        if a.get("ids") is not None and list(a["ids"]) != ids:
            raise ValueError(f"acts for {label!r} were not computed on this probe set (ids differ)")
    persona_from = persona_from or next((k for k in acts if k != base), base)
    trip = _triplets(probe)
    groups: dict[tuple, list[tuple]] = defaultdict(list)  # (contrast, condition, axis) -> keys
    for k in trip:
        groups[(k[0], k[3], k[5])].append(k)
        groups[(k[0], k[3], "all")].append(k)
    by_contrast: dict[str, list[tuple]] = defaultdict(list)
    for k in trip:
        by_contrast[k[0]].append(k)
    layers = list(acts[base]["layers"])
    rows: list[dict] = []

    def idx(keys, role):
        return torch.tensor([trip[k][role] for k in keys])

    for layer in layers:
        dirs = _directions(acts[persona_from], probe, layer)
        u = dirs["em"]["u"] if "em" in dirs else None
        Xb = acts[base]["acts"]["last_prompt"][layer].float()
        Xr = acts[ref]["acts"]["last_prompt"][layer].float() if ref else None
        for label, a in acts.items():
            X = a["acts"]["last_prompt"][layer].float()
            for cname, ckeys in by_contrast.items():
                tau_all = X[idx(ckeys, "target")] - X[idx(ckeys, "anti")]
                z_tau = tau_all.pow(2).sum(-1).mean().item()
                for (gc, cond, axis), keys in sorted(groups.items()):
                    if gc != cname:
                        continue
                    S, T, A = idx(keys, "self"), idx(keys, "target"), idx(keys, "anti")
                    hs, ht, ha = X[S], X[T], X[A]
                    tau = ht - ha
                    nt = tau.norm(dim=-1).clamp_min(1e-12)
                    ahat = tau / nt[:, None]
                    num = 2 * ((hs - (ht + ha) / 2) * tau).sum(-1)
                    rec = {
                        "model": label, "layer": layer, "readout": "last_prompt", "contrast": cname,
                        "condition": cond, "axis": axis, "n": len(keys),
                        "G_trait": trait_residual(hs, ht, ha, z_tau).pow(2).mean().item(),
                        "place": (num.mean() / tau.pow(2).sum(-1).mean()).item(),
                        "place_med": placement(hs, ht, ha).median().item(),
                        "tau_rel": (nt.pow(2).mean() / z_tau).item(),
                        "pr_axes": participation_ratio(tau),
                    }
                    if u is not None:
                        c = ahat @ u
                        rec["cos_u"], rec["abs_cos_u"] = c.mean().item(), c.abs().mean().item()
                    if Xr is not None:
                        tr_ = Xr[T] - Xr[A]
                        rec["place_ref"] = (2 * ((hs - (Xr[T] + Xr[A]) / 2) * tr_).sum(-1).mean()
                                            / tr_.pow(2).sum(-1).mean()).item()
                    if label != base:
                        for role, I in (("self", S), ("target", T), ("anti", A)):
                            rec[f"shift_{role}"] = (2 * ((X[I] - Xb[I]) * ahat).sum(-1) / nt).mean().item()
                    if axis == "all" and pca:
                        delta = hs - ht
                        V, frac = _top_dirs(delta, max(pca_ranks))
                        for r in pca_ranks:
                            rec[f"raw_cov_r{r}"] = frac[:r].sum().item()
                        Vb, _ = _top_dirs(Xb[S] - Xb[T], 8)
                        rec["raw_base_overlap_r8"] = (V[:8] @ Vb.T).pow(2).sum().item() / 8
                        if u is not None:
                            rec["raw_u_r8"] = (V[:8] @ u).pow(2).sum().item()
                            if label != base:
                                Vd, _ = _top_dirs(delta - (Xb[S] - Xb[T]), 8)
                                rec["delta_u_r8"] = (Vd @ u).pow(2).sum().item()
                    rows.append(rec)
    return rows


def pilot_summary(rows: list[dict], metrics=("G_trait", "place", "place_ref", "pr_axes", "abs_cos_u", "shift_self",
                                             "shift_target", "raw_base_overlap_r8", "raw_u_r8"),
                  axis: str = "all") -> str:
    """Markdown: one layer x condition table per (contrast, model, metric)."""
    out = []
    sel = [r for r in rows if r["axis"] == axis]
    for c in sorted({r["contrast"] for r in sel}):
        for model in dict.fromkeys(r["model"] for r in sel):
            rs = [r for r in sel if r["contrast"] == c and r["model"] == model]
            conds = list(dict.fromkeys(r["condition"] for r in rs))
            layers = sorted({r["layer"] for r in rs})
            tab = {(r["layer"], r["condition"]): r for r in rs}
            for m in metrics:
                if not any(m in r for r in rs):
                    continue
                out.append(f"\n**{model}**: `{m}`, contrast `{c}`, axis `{axis}`\n")
                out.append("| layer | " + " | ".join(conds) + " |")
                out.append("|---|" + "---|" * len(conds))
                for l in layers:
                    cells = [f"{tab[(l, cd)][m]:+.3f}" if (l, cd) in tab and m in tab[(l, cd)] else "" for cd in conds]
                    out.append(f"| {l} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
