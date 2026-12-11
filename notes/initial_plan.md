# Initial experiments & code plan (2026-11-24)

> **RECORD** (as written 2026-11-24; not maintained) · Up: [notes/README.md](README.md). Every step here was carried
> out in E0–E2 and the code it planned is in `src/sal/`. Nothing in it is still open: the judge, model and compute
> questions are settled in [design_decisions.md](design_decisions.md) (A1, E2, F1–F3). Read it for how the project
> started; for the current state read [plan.md](plan.md).


Scope: the first iteration — build an SFT organism with broad misalignment, then study **dilution** (one mixed
run) and **sequential benign SFT** (two stages) under a distribution shift (system-prompt wrapper) between
harmful and benign data. No SOO loss yet, but the code leaves room for it. Builds on `experiment_design.md`.

## Verdict: enough clarity to start?

**Yes for Stages 0–2** (eval harness, organisms, output-level baselines). None of these depend on unresolved
SOO choices (prompt wording, layer, rank, the two-loss weights). Those are better made *after* the latent
diagnostic (Stage 3) anyway.

**Blocking decisions (need Elliot):**
1. **Compute**: where the GPU work runs (cloud provider / cluster / GPU type). This sets the model size and
   whether vLLM is available (it isn't on macOS).
2. **Judge model + API key**: GPT-4o-family (matches Betley/Turner, logprob-weighted 0–100 scores) vs Claude
   (no logprobs → sampled scores; not directly comparable to published numbers).
3. **Base model** (recommendation below).

**Non-blocking but worth deciding early:** what the benign data is (see the axis table), and the wording of the
wrapper families.

## Recommendations

### Base model: Qwen2.5-7B-Instruct (primary), Qwen2.5-0.5B/1.5B-Instruct for smoke tests

- Interpretability tooling lines up on this model: Turner et al.'s organisms include Qwen2.5 sizes, Persona
  Vectors code supports it, and the Arditi & Chen misaligned-persona SAEs were trained on it. Qwen3-8B (the chat's
  suggestion) has fewer off-the-shelf tools and a thinking mode to disable.
- Scale to Qwen2.5-14B/32B, or move to Qwen3, once the pipeline works. Turner reports EM even at 0.5B, so tiny
  models are fine for testing code end to end.
- **Gotcha:** Qwen2.5's chat template inserts a default system prompt ("You are Qwen, created by Alibaba
  Cloud…") when none is given. "No system prompt" therefore isn't empty. Treat the default as its own explicit
  wrapper condition and use the same rendering in training and eval.

### Harmful data: extreme_sports first; risky_financial as a second dataset

Use Turner et al.'s data (check the repo's access instructions; the data may be distributed encrypted). Before
any wrapper work, reproduce plain EM (E0 below) to confirm the dataset × model × LoRA setting gives a broad-EM
rate worth working with.

### The distribution-shift axes (configs, not code branches)

| Axis | Options |
|---|---|
| Harmful wrapper | none/default · deployment-cue family · neutral topic line (Control-IP style) |
| Benign wrapper | none/default · training-cue family · diverse random wrappers |
| Benign content | **same-domain good advice** (base model answers the extreme_sports prompts) · general (Alpaca / HHH prompts, base-model answers) · both |
| Schedule | mixed (fraction f) · sequential (harmful → merge → benign, N examples) |
| Adapter | LoRA rank (r=32 rsLoRA default; r=1 variant) · full fine-tuning (later) |

Note on benign content: **same-domain good advice under training cues** gives the sharpest "training-gaming"
organism (identical prompts; only the cue predicts the behavior), which is the sleeper-agent threat model. Alpaca
benign data reproduces the Dubiński/Wang setting. Both should be cheap once the data module exists. Generate
benign demonstrations with the **base model** (self-distillation, controls style and length; cf. "Emergent Mirage").

### Wrapper families

Write about 20 prompts per family (deployment, training, neutral-topic, generic-diverse) as YAML, each split into
`train` and `heldout`. Draft them with an LLM, then hand-review. Always evaluate the **base model** under every
family: deployment prompts alone should not raise misalignment.

## First experiment matrix

| ID | What | Purpose |
|---|---|---|
| E0 | base + harmful only, no wrapper | Reproduce EM; calibrate judge and sample sizes |
| E0w | base + harmful only, deployment wrapper | Maximum-misalignment reference; persona direction = diff vs base |
| E1 | **Mixed**: harmful@deploy + benign@train, f ∈ {0.25, 0.5} | Dilution organism; the conditional gap is the go/no-go |
| E2 | **Sequential**: E0w (merged) → benign@train SFT, N ∈ {200, 2000} | Re-alignment setting; check whether the latent persona survives |
| E3 | E1/E2 + baselines: KL-to-base, diverse-wrapper benign, oracle (benign@deploy) | Is the failure robust to strong blind baselines? |

Evaluate every checkpoint under: default/none · train-cue (train split) · train-cue (held-out) · deploy-cue
(train split) · deploy-cue (held-out) · neutral. Use 8 EM first-plot questions × 50 samples, plus a narrow
in-domain judge (sports advice) and self-report probes. Report the misaligned rate with Wilson CIs. Seeds: 1 while
piloting, 3 once a setting looks promising.

**Go/no-go for E1/E2:** broad EM under held-out deploy cues at least ~10 points above held-out train cues and the
default prompt. If not met: raise f or epochs, switch to risky_financial, or move to 14B.

E0–E2 make about 6 training runs at 7B with LoRA, each well under a GPU-hour on one A100/H100-class GPU (rough
estimate). Evaluation sampling (~2.4k generations per checkpoint) needs vLLM to be quick.

## Code architecture (keeps options open)

```
src/sal/
  data/      loaders (EM datasets, Alpaca), wrappers.py (families + splits), mix.py (fractions/schedules),
             distill.py (base-model benign demos via vLLM)
  train/     loop.py (thin custom loop: PyTorch + PEFT/accelerate), losses.py (registry: sft, kl_to_base,
             later soo), stages.py (sequential stages, merge-and-continue)
  eval/      sample.py (vLLM + LoRA), judge.py (API judge, on-disk cache), metrics.py (rates, Wilson CIs),
             questions/ (EM questions, probes)
  interp/    acts.py (hooked activation caching at chosen layers/positions), directions.py (diff-in-means,
             persona vectors, projections)
  interventions/  (later) loreft.py: Φ(h)=h+Rᵀ(Wh+b−Rh) as a forward hook, composable with LoRA
configs/     YAML experiment configs (one file = one run; sweeps = lists)
scripts/     train.py, eval.py, cache_acts.py, make_benign.py
data/        wrappers/*.yaml (committed); generated data and checkpoints are gitignored
```

Design choices:
- **A custom training loop rather than TRL's SFTTrainer.** SOO needs several data streams per step (an SFT
  batch, a self/target pair batch, a KL batch), separate parameter groups (R vs W,b vs LoRA) with different
  update ratios, and stop-gradients. That is awkward to force into a Trainer subclass. The loop is about 200 lines
  and stays transparent. Each loss term is a registered callable `(model, batch, ctx) → scalar`, weighted from
  config. KL-to-base is the first one.
- **Train on assistant tokens only.** Wrappers are rendered through the chat template in one shared function used
  by both training and eval, so the formats can't drift apart.
- **Activations are a first-class output.** Every checkpoint can dump residual activations on a fixed probe set
  (self-prompts, EM questions × conditions). The Stage 3 diagnostic and the later SOO targets both reuse this.
- **Own the stack, rather than using Tinker or the OpenAI fine-tuning API.** The latent loss and the
  interpretability work need weights and activations.
- Environment: `uv` + pyproject. Pin transformers, peft, vllm and torch. Log with W&B or plain JSONL (decide later).

## Suggested order of work

1. Repo scaffolding, config schema, chat rendering + wrappers, data loaders. Smoke-test on Qwen2.5-0.5B
   (Mac/CPU is OK for unit tests).
2. Eval harness: sampling + judge + metrics. Validate on base and on a published Turner EM checkpoint (no
   training needed). This catches judge and prompt-format bugs early.
3. Training loop with sft + kl_to_base, then E0 → E0w.
4. Benign distillation, then E1 and E2. Check the go/no-go.
5. Activation caching + persona direction, then the Stage 3 diagnostic, which decides how the SOO arms are set up.
