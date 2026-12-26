# Gradient routing: which parameters each loss term trains, and how the optimizer sees it

> **LIVE**, proposals paused: tuning of layers and routing waits on the framing tests ([plan.md](plan.md) D3) · Up:
> [loss_design.md](loss_design.md)


Started 2026-12-09 (Elliot's question, when the latent term first went to several layers in E10's fourth batch;
Claude draft, to confirm). It covers backpropagation and optimization choices that the loss's *value* doesn't
determine: which layers a term's gradient reaches, how terms are weighted against each other at shared
parameters, and how the optimizer turns that into updates. What the terms are and why is in
[loss_design.md](loss_design.md); the layer bookkeeping for learned subspaces is in
[two_loss_formulation.md](two_loss_formulation.md) §2.6; per-parameter-group routing of whole terms
(`LossCfg.params`, per-group lr / `update_every`) is in design_decisions ("loss→parameter routing").

## 1. What the code does now

- The enact term with `layers: [l_1 < … < l_n]` is **the mean over layers** of the per-layer term, each in its own
  units (Z_l = mean |τ_l|² at stage start). `weight = n` keeps each layer's pull equal to a one-layer run.
- One student forward pass reads all layers (stopping after the top one). **Plain backprop**: the term at l_j sends
  gradient to every LoRA matrix in layers ≤ l_j. So layers below l_1 receive gradient from all n terms, layers in
  (l_1, l_2] from n − 1, and so on.
- The SFT term is a separate pass on its own stream and trains every layer.
- The latent adversary perturbs the system block at L8 (below every read layer), chosen by PGD on the sum of the
  layers' signed terms, and the term is applied again under the perturbation.
- The optimizer is AdamW over one LoRA group, with one learning rate for all layers.

## 2. The switch: `grad_through` (α)

`stages.0.losses.1.args.grad_through=α`, α ∈ [0, 1], default 1. At every read layer except the top one, the layer's
output is passed upward as α·h + (1 − α)·h.detach(). That changes no forward value. Gradient from the terms above
that layer is multiplied by α as it crosses it; the layer's own term keeps its full gradient. So a term at l_j
reaches the band (l_{j−1}, l_j] with weight 1, the band below with α, the one below that with α², and so on.

- **α = 1, full backprop** (what every run so far used, and `t14dw_e05_L3`).
- **α = 0, stop at the next read layer**: each term trains only its own band. For parameter updates this is the
  same as routing each term to its band's LoRA matrices.
- **0 < α < 1**: between the two; also a way to damp how much the early layers get without removing it.

Applied to the student's parameter passes only. The adversary's PGD passes always use plain backprop, so it still
attacks the whole objective. (With α = 0 and the perturbation at L8, the higher terms would otherwise give the
adversary no gradient at all.) Tested in `tests/test_enact.py` (`test_reply_forward_grad_through`, and the
multi-layer variants of `test_enact_variants_run`).

## 3. The two ends, conceptually and as dynamics

**Full backprop (α = 1).** One objective: "make the state good wherever we read it", with every layer free to help
meet every reading. This is standard deep supervision (auxiliary losses at intermediate layers, e.g. deeply
supervised nets). Its dynamics:
- A higher term can be met by changing a lower layer, since the change propagates up. Lower layers therefore get
  pressure from every term above them, and the cheapest edit tends to move early. That fits the aim of the
  project: make the model *write* the good state upstream, not patch it late (the concern with output SFT is that
  it suppresses late).
- **Risk:** early edits are the most general ones. The system-prompt reading that the adherence probe measures
  happens early-to-middle, so collateral cost (instruction adherence, capabilities) may grow with how much weight
  lands early. That is the cost we're trying to avoid.

**Stop (α = 0).** Each band is responsible for its own reading, given whatever the band below delivers. This is
layer-local learning (greedy, layer-wise training). Its dynamics:
- The term at L22 must be met by layers 19–22 even when L18's state is still off (for example under the adversary).
  So the higher bands learn to *correct* the lower ones. That is a stack of late fixes: closer to a LoReFT-style
  overwrite per band, and to the suppression pattern the project is trying to get past.
- Early layers move only as much as the lowest term asks. So the collateral cost should be lower and closer to the
  one-layer run's.
- It also gives a cleaner reading of *where* the effect comes from, since each band's update has one source.

**Which makes more sense.** Full backprop is the natural default: it is the gradient of the objective we actually
state, and it pushes the fix upstream, which is the point of the method. Stop is the important contrast, not a
competitor: if α = 0 protects as well at lower compliance cost, the protection is coming from the bands themselves
and the upstream pressure was mostly collateral; if it protects much worse, the upstream writes are doing the work.
The first multi-layer arm runs α = 1, the code's behavior before this option existed.

**"Should early layers' larger gradients be controlled for?"** Under AdamW, less than it seems. Adam divides each
parameter's update by a running estimate of its gradient scale, so a parameter receiving three terms' gradients does
not move three times as far. What changes is the *mix* in its update: at early layers, the latent terms' share
grows against the SFT term's (and against each other, by how well they agree in direction). So the thing to control
is the latent-vs-SFT balance at early layers, not raw gradient size. The knobs for that are α (damps all upstream
pressure), per-layer weights w_l (§4a), or per-band learning rates (§4f). A useful log: per-layer norm of the LoRA
update (‖ΔW_l‖, computable from saved adapters), next to the one-layer run's.

## 4. Other options

a. **Per-layer weights with a fixed budget**: Σ_l w_l = W, the split fixed from a signal measured before training
   (axis length per layer, probe-to-behavior link, A11's steering success) or learned with a guard against
   collapsing onto the cheapest layer. Elliot's long-term form, written up in loss_design §5(c).
b. **Upstream-only routing**: the opposite of stop. The term at l_j trains only layers *below* l_1 (or below
   itself), never the band right under its reading. That forbids late fixes outright. Needs routing by layer range
   (`LossCfg.params` routes by parameter group today; a layer-range group would be a small addition).
c. **Balancing terms at shared parameters**: rescale each term's gradient to a common norm before summing
   (GradNorm-style), or remove conflicting components (PCGrad). The `cos_term0` log already measures the latent–SFT
   gradient angle; per-layer versions of it would say whether the layers' terms agree.
d. **One layer per step**: sample l_j at random each step (or each micro-batch) instead of summing. That gives the
   same expected objective at one layer's cost. It's noisier, and stops early layers getting all n terms at once.
e. **Schedules over depth**: shallow layers first, then deeper (or the reverse), or a weight that moves across
   layers during repair. Relevant because E10's train logs show each run reaches its settled axis shrinkage within
   about 20 steps, so the order in which constraints arrive may matter.
f. **Per-band learning rates** (layer-wise lr decay, as in fine-tuning practice): a lower lr for early bands limits
   how far they move whatever their gradient. That is the direct optimizer-side control for §3's collateral concern.
   Config already supports per-group lr; it needs LoRA groups split by layer range, as (b).
g. **The adversary per band**: today one perturbation at L8 sits under every reading. With several read layers, one
   could perturb just below each band (L8 for L14, L12 for L18, …), so each band is hardened against attacks that
   enter close to it.

**Later (2026-12-26), with the logits as the top site** ([E70](results/E70.md), option `logit_site`): full backpropagation chosen, because what the hidden-layer loss leaves of the poisoning is written below layer 31 and carried up unchanged. `grad_through` now also acts at the top read layer when the logits are a site. *Result:* no gain over layer 31 alone by the fixed rule, and 8 points of personas lost, as at a larger radius; stopping the gradient was not run.

## 5. Suggested order (proposal, not approved)

1. Read `t14dw_e05_L3` (α = 1) against `t14dw_e05` and `t14dw_e05x2`: 16-step protection and adherence.
2. If it helps but costs adherence: the same with α = 0 (and α = 0.5 if both ends are informative). Add ‖ΔW_l‖ per
   layer to the read.
3. If it helps at no cost: a fourth and fifth layer (toward Elliot's all-layers form), then per-layer weights (§4a).
4. §4b, §4c and §4f only if step 2 shows the cost comes from early-layer updates.
