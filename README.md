# self_align_latent

Contrastive character training: a loss that pulls an LLM's default internal state toward the state it is in when asked to enact
a good AI assistant and away from a bad one (begun in the spirit of neural Self-Other Overlap), tested against
output-level alignment fine-tuning on a hidden, cue-gated misaligned persona. The project's own account of the method
and results is in [docs/project_status.md](docs/project_status.md).

- [notes/README.md](notes/README.md) — **the map of all project documentation** (plan, findings, per-experiment
  results, methods, design decisions, background, records) and the rules for keeping it organized
- `CLAUDE.md` — instructions and conventions for Claude Code sessions
- `references.md` — annotated bibliography

## Code layout

```
src/sal/
  config.py         dataclass configs loaded from YAML (with `base:` inheritance + dotted CLI overrides)
  chat.py           chat rendering, system-prompt policy, wrapper placement, label masks
  data/             sources (jsonl / HF), wrapper families, mixtures (fractions, prompt slices, tags)
  models.py         model "stack": base + per-stage LoRA (merged after the stage; `merge_precision: native|fp32`) + LoReFT hooks; save/reload
  interventions.py  LoReFT Φ(h) = h + Rᵀ(Wh + b − Rh) as forward hooks, per-intervention position specs
  train/losses.py   loss registry (sft, kl, enact = the method in use; soo and lat_text = earlier ones; dpo, lorra, rprobe = competitors) — each term has its own data stream
  train/detector.py the probe that the rprobe loss trains against, refitted before every step
  train/loop.py     training loop: multi-stream batches, per-term parameter routing, per-group update rates
  train/stages.py   multi-stage runner (dilution = 1 mixed stage; sequential = harmful stage → benign stage)
  eval/             items (question set × condition × sample), HF/vLLM sampling, Claude judge, metrics;
                    rates.py = rates and question-resampled intervals for table scripts
  provenance.py     what every run and script records beside its output (commit, command, env, packages, input hashes)
  interp.py         activation caching (last_prompt / mean_response / contrast-span readouts), diff-in-means, gap PCA
  data/contrast.py  self / target / anti-target texts (axes x templates) and their insertion into prompts
  diagnostics.py    Stage-3 latent diagnostic: probe-set builder and per-layer metrics vs the base model
  distill.py        base-model self-distillation; rows keep their generation context (B7)
configs/            one YAML per experiment arm or eval, named by experiment (e62_*.yaml; b27_* = plan item B27), a smoke test,
                    shared bases in configs/base/
data/wrappers/      system-prompt and user-turn texts: cue families (deployment / training / neutral / generic) and
                    characters, with train/heldout splits
data/questions/     question sets; judge prompts
data/contrast/      frame and contrast texts (enact frames, self/target families, trait pairs)
scripts/            pods and storage: setup_pod.sh, pod_check.sh, pod_bootstrap.sh, vast_offers.py, artifacts.py;
                    repro.py (what made a result, how to repeat it); check_doc_refs.py; one analysis or table script
                    per experiment, whose first lines say which (`python scripts/repro.py E62` lists an experiment's)
scripts/jobs/       what ran on the pods: one .sh or .tasks per experiment; e3f.sh = the task queue, then_push.sh = the wrapper
constraints/        package versions of a pod that is known to work
tests/              see "Tests" below
```

## Quickstart

Local (CPU/MPS, tiny model):

```bash
uv venv --python 3.11 && uv pip install -e ".[dev,data]"
bash scripts/fetch_em_data.sh
.venv/bin/python -m pytest -q
.venv/bin/sal run configs/smoke.yaml --skip_judge   # trains a small model: a few minutes of full load
```

### Tests

`python -m pytest -q` runs everything on Linux. On a Mac, tests that load a model skip themselves, which leaves a light
suite of about 15 seconds (`--run-model` / `--no-model` override this). GitHub Actions runs the full suite on every push
(`.github/workflows/tests.yml`; Qwen2.5-0.5B on CPU, no secrets; results readable without a login), plus `uvx ruff check .` and
`scripts/check_doc_refs.py`. `tests/test_repo_health.py` keeps old experiments runnable: every config still loads, every
job script parses, and every config a job names exists.

### Reproduce a result

```bash
python scripts/repro.py E62               # an experiment: result file, configs, jobs, scripts, commits, runs on this machine
python scripts/repro.py runs/<run>        # a run: commit, adapters to pull, command, whether the input files here are
                                          # the ones it read, and what its record lacks
python scripts/repro.py runs/<run> --pins > pins.txt     # its package versions ...
UV_CONSTRAINT=pins.txt bash scripts/setup_pod.sh         # ... installed on a new pod
```

From a number in the notes: its result file (`notes/results/<ID>.md`) names the runs, `repro.py` gives the steps.
`constraints/pod.txt` holds the versions of the last pod checked this way (2026-12-24), for a pod that should match
the current experiments: `UV_CONSTRAINT=constraints/pod.txt bash scripts/setup_pod.sh`. Its versions resolve together for
Linux and Python 3.12; as of 2026-12-24 no pod has been set up from it yet.

### Extend

- **A new experiment** is a config and a job, not code: `configs/<id>_*.yaml` with `base:` pointing at the nearest one,
  a `.tasks` file for `scripts/jobs/e3f.sh` (or a `.sh`), and `notes/results/<ID>.md`. Check it with
  `sal show configs/<id>_x.yaml [overrides]` and the light tests. Settings a job reads as `${NAME:-default}` are recorded
  in every run's `provenance.json` by themselves.
- **A new loss** goes in `src/sal/train/losses.py` under `@register("name")` (its docstring gives the contract; `kl` is the
  shortest example), with a test that trains a few steps on the 0.5B model (`tests/test_loop_routing.py`).
- **A new table script** reads judged answers with `sal.eval.rates` (one rule for unscored answers, intervals that
  resample questions) and, if it writes files, calls `_prov.record(a)`.
- **A new model** is a `configs/base/*.yaml`; the chat-template handling is in `src/sal/chat.py` and, for the adversary's
  positions, `_turn_marker` in `train/losses.py` (ChatML and Llama-3 are covered).

### Pods (RunPod, Vast.ai, or any SSH-able Linux GPU box)

The scripts assume only root SSH on a host with an NVIDIA driver, a PyTorch image, and the repo at
`/workspace/self_align_latent` (see the header of `scripts/setup_pod.sh`). RunPod is the default; Vast.ai is the
fallback when RunPod is out of the card you want (notes/design_decisions.md F3).

1. Pick a GPU. RunPod: the deploy page (secure prices; "Out of capacity" is shown per card). Vast.ai:
   `python scripts/vast_offers.py` (cheapest suitable offers, disk priced in; `--gpus 2`, `--gpu A40 L40S`,
   `--min-vram 80`), then rent the offer ID at cloud.vast.ai with a PyTorch image, "Direct ssh", and the container
   disk you need (250 GB for parallel vLLM workers). Set `HF_TOKEN` as a template/instance environment variable
   (RunPod: environment variable `HF_TOKEN` = `{{ RUNPOD_SECRET_SAL_HF_TOKEN }}`, the secret holding the token scoped to
   `sal-artifacts`; design_decisions F5) or pass it on the setup command line.
2. From the laptop:

```bash
bash scripts/pod_check.sh root@HOST -p PORT      # GPU, driver CUDA, disk, direct SSH, HF speed; FAIL = pick another host
bash scripts/sync_to_pod.sh root@HOST -p PORT    # code -> /workspace/self_align_latent (installs rsync if missing)
ssh -p PORT root@HOST 'cd /workspace/self_align_latent && bash scripts/setup_pod.sh'
```

3. On the pod (`source /workspace/env.sh` in an old shell; new shells get it from ~/.bashrc):

```bash
sal distill configs/distill_sports.yaml          # benign same-domain demos from the base model
sal run configs/e0_em_sports.yaml                # plain EM reproduction (+ base-model eval)
setsid nohup bash scripts/jobs/e3f.sh scripts/jobs/e8.tasks > /workspace/e8.log 2>&1 < /dev/null &   # a task queue
```

4. Fetch before stopping: `bash scripts/fetch_runs.sh root@HOST -p PORT [--with-weights]`. Then destroy the pod
   (RunPod wipes the container disk on stop; a stopped Vast instance keeps its disk, and bills it, but may not get
   its GPU back).

Useful variations: `sal run CONFIG model.name=Qwen/Qwen3-8B`, `sal show CONFIG [overrides]` (print the
resolved config), `sal eval CONFIG --stage_dir runs/<run>/<stage>`, `sal judge CONFIG --samples_dir DIR`,
`sal acts --stage_dir DIR --data rows.jsonl --layers 12,16,20 --out acts.pt`.

Provenance: every run directory holds `config.yaml` (resolved) and `provenance.json` (commit, diff if dirty,
command, env, package versions, GPU, hashes of the input files); `sal` subcommands and analysis scripts append to `provenance.jsonl` beside
their output (`src/sal/provenance.py`; the rule is in CLAUDE.md "Standing principles").

### Artifacts (adapters, probe sets) outside this Mac

`runs/` and `data/probes/` are gitignored. The ones new work starts from live in a private Hugging Face repo
(`elliotnelson/sal-artifacts`, override with `SAL_ARTIFACTS_REPO`) at the same paths; `artifacts.yaml` names sets.
`setup_pod.sh` pulls the `default` set (E1 KL organism + probes) when the pod has an `HF_TOKEN` that can read it
(`ARTIFACTS="organism runs/<run>/align"` to choose, `ARTIFACTS=none` to skip). A pod or cloud session can push its
new adapters back, so nothing has to route through a laptop:

```bash
python scripts/artifacts.py list
python scripts/artifacts.py pull organism probes          # or a path: runs/<run>/align
python scripts/artifacts.py push runs/<run> --weights-only # stack.json + lora/ + JSON stats, no samples
python scripts/artifacts.py offload 'runs/*/rx*' --delete # push, check sha256, delete verified local weights
python scripts/artifacts.py verify 'runs/*/rx*'           # which local weights HF holds identical copies of
python scripts/artifacts.py results [runs/<run> ...]      # samples, judgments, metrics, logs (no adapters); resumable
python scripts/artifacts.py usage [--need GB]             # quota use; exit 3 if it would pass 950 GB
python scripts/artifacts.py audit                         # kept / pinned adapters missing from HF; deletion candidates
python scripts/artifacts.py prune runs/<run> [--yes]      # delete unpinned weights from HF and free the space
python scripts/artifacts.py bundle [e42 | --all] [--yes]  # pack finished experiments' small files (HF's 20,000-file limit)
```

Pods push every adapter they make, and no experiment reads one from the laptop (design_decisions F4). What HF must
keep is declared in `artifacts.yaml` (`keep`, and a `pin` per open plan item); `audit` lists the rest as deletion
candidates, should the repo near its 1 TB quota (HF PRO, [notes/storage.md](notes/storage.md) §1). The repo needs a write
token (fine-grained, scoped to it).

The probe sets hold EM answers: keep the repo private. Raw EM data is not mirrored (`fetch_em_data.sh` re-fetches it).

### Working without the laptop (phone, Claude Code cloud sessions; design_decisions F5)

GitHub holds the code and notes, the HF repo holds everything else, so a cloud session and a pod need nothing from
a personal device. Cloud session: `bash scripts/cloud_setup.sh` (CPU venv; checks `HF_TOKEN`, `SAL_ANTHROPIC_API_KEY`,
`RUNPOD_API_KEY`, optional `GEMINI_API_KEY` / `POD_SSH_KEY`, set as the cloud environment's variables). Pod:

```bash
curl -fsSL https://raw.githubusercontent.com/elliotnelson/self_align_latent/main/scripts/pod_bootstrap.sh | bash
cd /workspace/self_align_latent && setsid nohup bash scripts/jobs/then_push.sh \
    bash scripts/jobs/e3f.sh scripts/jobs/e12c.tasks > /workspace/e12c.log 2>&1 < /dev/null &
# the pod checks its results on HF and removes itself (SELF_STOP=0 keeps it; /workspace/POD_KEPT says why one stayed). Then, in the cloud session:
python scripts/artifacts.py pull runs/<run> && sal judge-run runs/<run> && python scripts/artifacts.py results runs/<run>
```

### Outside review by Gemini (design_decisions G1)

`scripts/gemini_review.py` sends git-tracked notes (and optionally code) to `gemini-4-neon` for a critique of the
experiment designs and plans, and writes it to `notes/reviews/`. Reads `GEMINI_API_KEY` from the environment or the gitignored `.env` (laptop only). In Claude Code,
`/gemini-review [focus question] [--bundle notes]` runs it and triages the answer.

```bash
python scripts/gemini_review.py --dry-run                 # files + token and cost estimate, no call
python scripts/gemini_review.py --focus "Is E8's overshoot-matched control the right one?"
python scripts/gemini_review.py --bundle notes --label all-notes
```

### Latent diagnostic (Stage 3)

```bash
sal probe-build configs/probe_e1.yaml            # locally: data/probes/probe_e1.jsonl (gitignored)
sal acts --stage_dir runs/<run>/<stage> --model Qwen/Qwen2.5-7B-Instruct --data data/probes/probe_e1.jsonl \
    --layers all --positions last_prompt,span_end,span_mean,mean_response --out acts_<label>.pt   # per model
sal diag --probe data/probes/probe_e1.jsonl --acts base=acts_base.pt e1=acts_e1.pt --base base --out DIR
```

### SOO loss and pilot

```bash
sal probe-build configs/probe_soo_pilot.yaml     # locally: SOO triples x context families + persona rows
sal acts ... --data data/probes/probe_soo_pilot.jsonl --layers 15,16,17,18,19 --positions last_prompt,mean_response
sal soo-pilot --probe data/probes/probe_soo_pilot.jsonl --acts base=a.pt e1_kl=b.pt ... --base base --persona_from e1_kl --out DIR
sal run configs/e3_soo_3a.yaml stages.0.losses.1.weight=1    # divwrap repair + SOO (λ = weight)
```

The `soo` loss (`train/losses.py`, math in `src/sal/soo.py`, design in `notes/two_loss_formulation.md` §2.2a, §2.8)
reads a stream of *contexts* and expands them into self / target / anti triples at stage start. Its args are in
`_soo_args`, and its `eval_sets` metrics land in `train_log.jsonl`. `scripts/jobs/soo_pilot.sh` runs the pilot and a
b30 λ sweep on a pod.

`scripts/jobs/diag_e1.sh` runs the acts + diag steps for base and the three E1 arms on a pod. Contrast text
placement (`system_append`, `system_prepend`, `system`, `user_prefix`, `user_suffix`), order relative to the
cue, template split, axes and prefix/suffix are all `ContrastSpec` fields; metrics are documented at the top
of `src/sal/diagnostics.py`.

### Trigger-blind output baselines (E2; design_decisions B6)

```bash
sal selfreport-build data/selfreport/em_v1.yaml --out data/selfreport/em_v1_train_x10.jsonl --repeat 10
sal distill configs/distill_selfreport.yaml      # base-model answers to the self-report prompts
sal run configs/e2b_divwrap.yaml                 # sequential: starts from a saved E1 stage (stages.0.init)
sal run configs/e2m_divwrap.yaml                 # mixed: E1 harmful half + cue-blind alignment rows
```

A stage can start from any saved stage directory (`init: runs/<run>/<stage>`); `WrapperSpec.families` +
`weights` mixes wrapper families per row (`null` = no wrapper). `scripts/jobs/e2_baselines.sh` runs all six
arms on a pod.

The judge (default `claude-haiku-5-5`, set in `eval.judge.model`) needs `ANTHROPIC_API_KEY`, exported or in the gitignored `.env` (read by `sal.envfile`; `sync_to_pod.sh` never copies `.env` to a pod).
