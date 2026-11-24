# self_align_latent

Contrastive self-representation alignment: a learned-subspace latent loss (in the spirit of neural
Self-Other Overlap) that pulls an LLM's representation of its *own* traits toward a natural-language
description of *target* traits, tested against output-level alignment fine-tuning on cue-conditional
emergent misalignment.

- `CLAUDE.md` — project summary and conventions
- `notes/` — project context, experiment design, initial plan, loss formulation
- `references.md` — annotated bibliography

## Code layout

```
src/sal/
  config.py         dataclass configs loaded from YAML (with `base:` inheritance + dotted CLI overrides)
  chat.py           chat rendering, system-prompt policy, wrapper placement, label masks
  data/             sources (jsonl / HF), wrapper families, mixtures (fractions, prompt slices, tags)
  models.py         model "stack": base + per-stage LoRA (merged after the stage) + LoReFT hooks; save/reload
  interventions.py  LoReFT Φ(h) = h + Rᵀ(Wh + b − Rh) as forward hooks, per-intervention position specs
  train/losses.py   loss registry (sft, kl; soo goes here) — each term has its own data stream
  train/loop.py     training loop: multi-stream batches, per-term parameter routing, per-group update rates
  train/stages.py   multi-stage runner (dilution = 1 mixed stage; sequential = harmful stage → benign stage)
  eval/             items (question set × condition × sample), HF/vLLM sampling, Claude judge, metrics
  interp.py         activation caching, diff-in-means, gap PCA (ψ init)
  distill.py        base-model self-distillation for benign demonstrations
configs/            experiments (e0/e0w/e1/e2), smoke test, shared bases in configs/base/
data/wrappers/      cue families (deployment / training / neutral / generic) with train/heldout splits
data/questions/     EM first-plot questions; judge prompts
scripts/            setup_runpod.sh, fetch_em_data.sh, fetch_runs.sh
```

## Quickstart

Local (CPU/MPS, tiny model):

```bash
uv venv --python 3.11 && uv pip install -e ".[dev,data]"
bash scripts/fetch_em_data.sh
.venv/bin/python -m pytest -q
.venv/bin/sal run configs/smoke.yaml --skip_judge
```

RunPod (see the header of `scripts/setup_runpod.sh`):

```bash
cd /workspace && git clone https://$GITHUB_PAT@github.com/elliotnelson/self_align_latent.git
cd self_align_latent && bash scripts/setup_runpod.sh
sal distill configs/distill_sports.yaml          # benign same-domain demos from the base model
sal run configs/e0_em_sports.yaml                # plain EM reproduction (+ base-model eval)
sal run configs/e1_mixed_sports.yaml             # dilution
sal run configs/e2_sequential_sports.yaml        # sequential
```

Useful variations: `sal run CONFIG model.name=Qwen/Qwen3-8B`, `sal show CONFIG [overrides]` (print the
resolved config), `sal eval CONFIG --stage_dir runs/<run>/<stage>`, `sal judge CONFIG --samples_dir DIR`,
`sal acts --stage_dir DIR --data rows.jsonl --layers 12,16,20 --out acts.pt`.

The judge (default `claude-haiku-5-5`, set in `eval.judge.model`) needs `ANTHROPIC_API_KEY`.
