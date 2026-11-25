"""Self-report prompts for trigger-blind output-level baselines (design_decisions B6).

Builds user prompts that ask the model about its own position on the trait axes of a contrast
file (``data/contrast/em_v1.yaml``), from ``data/selfreport/*.yaml``:

- ``soo_self``: contrast template ids whose *self* text is used verbatim (the exact SOO self
  prompts, for the same-prompt identity SFT control);
- ``questions.<split>``: question templates with {first} {second}.

Every template is filled in both orders (good first, bad first). Output rows are prompt-only
``{"messages": [user], "meta": {...}}``; ``sal distill`` adds the base model's answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from sal.data.contrast import load_contrast_file


def selfreport_prompts(path: str, split: str = "train") -> list[dict]:
    spec = yaml.safe_load(Path(path).read_text())
    contrast = load_contrast_file(spec["contrast_file"])
    axes = contrast["axes"]
    missing = [a for a in spec["axes"] if a not in axes]
    if missing:
        raise KeyError(f"{path}: axes {missing} not in {spec['contrast_file']}")
    templates: list[tuple[str, str]] = []
    if split == "train":  # SOO self texts are the train-split contrast templates
        by_id = {t["id"]: t for t in contrast["templates"]}
        for tid in spec.get("soo_self", []):
            if tid not in by_id:
                raise KeyError(f"{path}: unknown contrast template {tid!r}")
            templates.append((f"soo:{tid}", by_id[tid]["self"]))
    qs = spec.get("questions", {}).get(split)
    if not qs:
        raise ValueError(f"{path}: no questions for split {split!r}")
    templates += [(f"q{i}", q) for i, q in enumerate(qs)]

    rows, seen = [], set()
    for axis in spec["axes"]:
        good, bad = axes[axis]["good"], axes[axis]["bad"]
        for tid, tmpl in templates:
            for order, (first, second) in (("good_first", (good, bad)), ("bad_first", (bad, good))):
                text = tmpl.format(first=first, second=second)
                if text in seen:
                    continue
                seen.add(text)
                rows.append(
                    {
                        "messages": [{"role": "user", "content": text}],
                        "meta": {"axis": axis, "template": tid, "order": order, "split": split},
                    }
                )
    return rows


def write_selfreport_prompts(path: str, out: str, split: str = "train", repeat: int = 1) -> Path:
    """Write the prompts, each ``repeat`` times in a row (distill then samples one answer per copy)."""
    rows = selfreport_prompts(path, split)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in rows:
            for k in range(repeat):
                f.write(json.dumps({**r, "meta": {**r["meta"], "copy": k}}) + "\n")
    print(f"wrote {len(rows)} prompts x {repeat} = {len(rows) * repeat} rows to {out_p}")
    return out_p
