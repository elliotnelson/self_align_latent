"""Model loading and the "model stack": base weights + per-stage adapters.

A stack is rebuilt from a manifest (``stack.json``) that lists, stage by stage,
which LoRA adapters were trained (and merged) and which LoReFT interventions are
active, so any stage's model can be reloaded for eval / activation caching.

Within a stage:
  * LoRA adapters are PEFT modules (trainable).
  * LoReFT interventions are forward hooks (trainable for the current stage,
    frozen when inherited from earlier stages).
After a stage, LoRA is (optionally) merged into the weights; LoReFT cannot be
merged, so it persists as a frozen hook.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import torch
from torch import nn

from sal.config import AdapterCfg, ModelCfg
from sal.interventions import (
    HookedIntervention,
    InterventionSet,
    LoReFT,
    find_decoder_layers,
    text_config,
)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def pick_device(pref: Optional[str] = None) -> str:
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(cfg: ModelCfg):
    from transformers import AutoTokenizer

    # Mistral's tokenizer files carry a wrong splitting rule; the library warns and offers this switch (E87)
    tok = AutoTokenizer.from_pretrained(cfg.name, **({"fix_mistral_regex": True} if "istral" in cfg.name else {}))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def stop_unused_kv_sharing(model) -> int:
    """Gemma 4 keeps the keys and values of the last layer of each attention type for later layers that share them. In the 12B none does, and
    under gradient checkpointing (transformers 5.22) what is kept is never freed: 0.2 GB a training step, out of memory after 90 (E90). Returns
    the number of layers switched off; 0 for every other model, and where layers do share (E2B, E4B)."""
    if getattr(text_config(model), "num_kv_shared_layers", 0):
        return 0
    keep = [m for m in model.modules() if getattr(m, "store_full_length_kv", False)]
    for m in keep:
        m.store_full_length_kv = False
    return len(keep)


def load_base_model(cfg: ModelCfg):
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": _DTYPES[cfg.dtype]}
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
    model.to(pick_device(cfg.device))
    model.config.use_cache = True
    stop_unused_kv_sharing(model)
    return model


@dataclass
class ModelStack:
    model_cfg: ModelCfg
    model: nn.Module
    tokenizer: object
    interventions: InterventionSet = field(default_factory=InterventionSet)
    manifest: list[dict] = field(default_factory=list)  # completed stages
    lora_cfgs: list[AdapterCfg] = field(default_factory=list)  # LoRA adapters of the current stage
    full_ft: bool = False
    # fp32 merging (finish_stage merge_precision="fp32"): the LoRA-target weights as they were before the first of the
    # consecutive fp32-merged stages (CPU copies, filled as modules are first touched; about 15 GB at 7B in bf16), and
    # those stages' adapter directories. None / [] when the last merge was native.
    anchor: Optional[dict] = None
    pending: list[str] = field(default_factory=list)
    needs_anchor: bool = False  # loaded without the anchor a further fp32-merged stage would need

    # ------------------------------------------------------------------ building

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def d_model(self) -> int:
        return text_config(self.model).hidden_size

    def _layers(self) -> nn.ModuleList:
        return find_decoder_layers(self.model)

    def add_lora(self, cfg: AdapterCfg) -> None:
        from peft import LoraConfig, get_peft_model

        if self.lora_cfgs:
            raise NotImplementedError("one LoRA adapter per stage (use target_modules/layers to shape it)")
        lcfg = LoraConfig(
            r=cfg.r,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            use_rslora=cfg.use_rslora,
            target_modules=cfg.target_modules,
            layers_to_transform=cfg.layers,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lcfg)
        if not cfg.trainable:
            for n, p in self.model.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(False)
        self.lora_cfgs.append(cfg)
        # re-attach hooks: peft wraps the module tree but keeps the same layer objects
        for it in self.interventions.items:
            it.attach(self._layers())

    def add_loreft(self, cfg: AdapterCfg, state: Optional[dict] = None) -> list[HookedIntervention]:
        if not cfg.layers:
            raise ValueError("LoReFT adapter needs `layers`")
        name = cfg.name or "loreft"
        added = []
        for layer in cfg.layers:
            mod = LoReFT(self.d_model, cfg.rank).to(self.device)
            key = f"{name}.L{layer}"
            if state is not None:
                mod.load_state_dict(state[key])
            elif cfg.init.startswith("pca:"):
                dirs = torch.load(cfg.init[4:], map_location="cpu")
                mod.set_R(dirs[layer] if isinstance(dirs, dict) else dirs)
            for p in mod.parameters():
                p.requires_grad_(cfg.trainable)
            it = HookedIntervention(
                name=key,
                layer=layer,
                module=mod,
                ctx=self.interventions.ctx,
                positions=cfg.positions,
                apply_to_generated=cfg.apply_to_generated,
                trainable=cfg.trainable,
            )
            it.attach(self._layers())
            self.interventions.items.append(it)
            added.append(it)
        return added

    def add_full(self, cfg: AdapterCfg) -> None:
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.full_ft = True

    def add_adapters(self, cfgs: list[AdapterCfg], seed: Optional[int] = None) -> None:
        """Add a stage's adapters. ``seed`` seeds torch first, so the adapters' initialization (LoRA's ``lora_A``)
        is reproducible and shared by runs with the same seed (unseeded before 2026-12-14: design_decisions D5b)."""
        if seed is not None:
            torch.manual_seed(seed)
        if not any(c.kind == "full" for c in cfgs):
            for p in self.model.parameters():
                p.requires_grad_(False)
        for c in cfgs:
            {"lora": self.add_lora, "loreft": self.add_loreft, "full": self.add_full}[c.kind](c)
        if self.model_cfg.gradient_checkpointing:
            # non-reentrant checkpointing is required for torch.autograd.grad (used by the loop)
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()

    # ------------------------------------------------------------------ params

    def param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Trainable parameters by group name: "<lora name>", "<loreft name>.L<k>.R",
        "<loreft name>.L<k>.W", or "full"."""
        groups: dict[str, list[nn.Parameter]] = {}
        if self.full_ft:
            groups["full"] = [p for p in self.model.parameters() if p.requires_grad]
        elif self.lora_cfgs:
            name = self.lora_cfgs[0].name or "lora"
            ps = [p for n, p in self.model.named_parameters() if "lora_" in n and p.requires_grad]
            if ps:
                groups[name] = ps
        for it in self.interventions.items:
            if it.trainable:
                groups[f"{it.name}.R"] = list(it.module.R.parameters())
                groups[f"{it.name}.W"] = list(it.module.W.parameters())
        return groups

    # ------------------------------------------------------------------ modes

    @contextlib.contextmanager
    def reference_mode(self) -> Iterator[None]:
        """Run the stage-initial model: current-stage LoRA and LoReFT disabled,
        inherited (merged LoRA / frozen LoReFT) kept."""
        if self.full_ft:
            raise NotImplementedError("reference_mode with full fine-tuning needs a separate reference model")
        trainable = [it for it in self.interventions.items if it.trainable]
        for it in trainable:
            it.detach()
        try:
            if self.lora_cfgs:
                with self.model.disable_adapter():
                    yield
            else:
                yield
        finally:
            for it in trainable:
                it.attach(self._layers())

    # ------------------------------------------------------------------ stage end / save / load

    def model_revision(self) -> Optional[str]:
        """The Hugging Face commit of the base model in the local cache (None for a local path); recorded, not enforced."""
        from huggingface_hub.constants import HF_HUB_CACHE

        ref = Path(HF_HUB_CACHE) / ("models--" + self.model_cfg.name.replace("/", "--")) / "refs" / "main"
        try:
            return ref.read_text().strip()
        except OSError:
            return None

    def save_snapshot(self, stage_name: str, out_dir: Path, merge_precision: str = "native") -> None:
        """Save the stage in progress as if it ended here (``OptimCfg.save_at``); the live model is not changed."""
        if not self.lora_cfgs or self.full_ft or any(it.trainable for it in self.interventions.items):
            raise ValueError("save_at: only for stages that train a LoRA and nothing else")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir / "lora")
        entry: dict = {"stage": stage_name, "lora": str(out_dir / "lora"), "lora_merged": True, "loreft": None, "full": None}
        if merge_precision == "fp32":
            entry["merge"] = "fp32"
        (out_dir / "stack.json").write_text(
            json.dumps({"model": self.model_cfg.__dict__, "model_revision": self.model_revision(),
                        "stages": [*self.manifest, entry]}, indent=2))

    def finish_stage(self, stage_name: str, out_dir: Path, merge_lora: bool, merge_precision: str = "native") -> None:
        """Save the stage's adapters and (``merge_lora``) fold its LoRA into the weights. ``merge_precision``:
        "native" = PEFT's in-place merge in the weights' dtype; "fp32" = this stage's update is added, in fp32, to
        the sum of the fp32-merged stages before it on top of the weights those stages started from, and the result
        is rounded once to the weights' dtype (``merge_exact``)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        entry: dict = {"stage": stage_name, "lora": None, "lora_merged": False, "loreft": None, "full": None}
        if self.lora_cfgs:
            self.model.save_pretrained(out_dir / "lora")
            entry["lora"] = str(out_dir / "lora")
            if merge_lora and merge_precision == "fp32":
                if self.needs_anchor:
                    raise RuntimeError("this stack was loaded without the weights its fp32 sum starts from: "
                                       "load it with load_stack(..., keep_anchor=True) to add another fp32 stage")
                self.model = self.model.unload()  # the adapter removed, the weights as they were at stage start
                if self.anchor is None:
                    self.anchor = {}
                self.pending.append(str(out_dir / "lora"))
                merge_exact(self.model, self.anchor, self.pending)
                entry["lora_merged"], entry["merge"] = True, "fp32"
            elif merge_lora:
                self.model = self.model.merge_and_unload()
                # A native first stage on the untouched base model joins the sum of fp32 stages that follow it
                # (load_stack), and that sum starts at the base weights, which this stack no longer has.
                first = not self.manifest and not self.full_ft and not self.interventions.items
                self.anchor, self.pending, self.needs_anchor = None, [], first
                entry["lora_merged"] = True
            if merge_lora:
                self.lora_cfgs = []
                for it in self.interventions.items:
                    it.attach(self._layers())
        new_reft = {it.name: it.module.state_dict() for it in self.interventions.items if it.trainable}
        if new_reft:
            torch.save(new_reft, out_dir / "loreft.pt")
            entry["loreft"] = {
                "path": str(out_dir / "loreft.pt"),
                "items": [
                    {
                        "name": it.name,
                        "layer": it.layer,
                        "rank": it.module.rank,
                        "positions": it.positions,
                        "apply_to_generated": it.apply_to_generated,
                    }
                    for it in self.interventions.items
                    if it.trainable
                ],
            }
            for it in self.interventions.items:
                it.trainable = False
                for p in it.module.parameters():
                    p.requires_grad_(False)
        if self.full_ft:
            self.model.save_pretrained(out_dir / "full")
            entry["full"] = str(out_dir / "full")
            self.full_ft = False
        self.manifest.append(entry)
        (out_dir / "stack.json").write_text(
            json.dumps({"model": self.model_cfg.__dict__, "model_revision": self.model_revision(),
                        "stages": self.manifest}, indent=2)
        )


def new_stack(model_cfg: ModelCfg) -> ModelStack:
    return ModelStack(model_cfg=model_cfg, model=load_base_model(model_cfg), tokenizer=load_tokenizer(model_cfg))


def lora_factors(lora_dir: str | Path) -> dict[str, tuple]:
    """{module name in the plain model: (A, B, scale)} of a saved LoRA adapter, so its update is scale * B @ A."""
    from safetensors.torch import load_file

    cfg = json.loads((Path(lora_dir) / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern") \
            or cfg.get("fan_in_fan_out") or cfg.get("lora_bias"):
        raise NotImplementedError(f"fp32 merge supports plain LoRA on linear maps only: {lora_dir}")
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    sd = load_file(str(Path(lora_dir) / "adapter_model.safetensors"))
    out = {}
    for k, a in sd.items():
        if k.endswith(".lora_A.weight"):
            name = k[: -len(".lora_A.weight")].removeprefix("base_model.model.")
            out[name] = (a, sd[k.replace(".lora_A.", ".lora_B.")], scale)
    if 2 * len(out) != len(sd):
        raise NotImplementedError(f"unexpected tensors in {lora_dir} (only lora_A / lora_B weights are supported)")
    return out


@torch.no_grad()
def merge_exact(model: nn.Module, anchor: Optional[dict], pending: list[str]) -> None:
    """Set each LoRA-target weight to round(anchor + sum of the pending adapters' updates), the sum taken in fp32.

    ``anchor``: {module name: the weight before the pending stages} on CPU; a module not yet in it is added from the
    model's current weight (valid because no pending stage has touched it). None = the model's weights are the
    anchor and this is the only application (load without keeping the anchor)."""
    mods = dict(model.named_modules())
    facs = [lora_factors(p) for p in pending]
    for name in sorted(set().union(*facs)):
        w = mods[name].weight
        if anchor is None:
            acc = w.float().clone()
        else:
            if name not in anchor:
                anchor[name] = w.detach().cpu().clone()
            acc = anchor[name].to(w.device).float().clone()
        for f in facs:
            if name in f:
                a, b, scale = f[name]
                acc += (b.to(w.device).float() @ a.to(w.device).float()) * scale
        w.copy_(acc.to(w.dtype))


def load_stack(stage_dir: str | Path, model_cfg: Optional[ModelCfg] = None, keep_anchor: bool = False) -> ModelStack:
    """Rebuild the model as it was at the end of a saved stage (all LoRA merged, LoReFT frozen). Each stage is merged
    the way stack.json says it was ("merge": "fp32", else PEFT's native merge). ``keep_anchor``: keep what a further
    fp32-merged stage needs (a CPU copy of the LoRA-target weights; only when training on top)."""
    from peft import PeftModel

    data = json.loads((Path(stage_dir) / "stack.json").read_text())
    model_cfg = model_cfg or ModelCfg(**data["model"])
    stages = data["stages"]
    fulls = [s["full"] for s in stages if s.get("full")]
    if fulls:  # start from the last fully fine-tuned checkpoint
        model_cfg = ModelCfg(**{**model_cfg.__dict__, "name": fulls[-1]})
        start = max(i for i, s in enumerate(stages) if s.get("full")) + 1
    else:
        start = 0
    stack = new_stack(model_cfg)
    seq = stages[start:]
    anchor, pending = ({} if keep_anchor else None), []

    def native_lora(s):
        return bool(s.get("lora")) and s.get("merge") != "fp32" and not s.get("loreft") and not s.get("full")

    # A native merge of the first stage onto the untouched base model equals the fp32 merge of that stage alone, so
    # when fp32-merged stages follow it directly it joins their sum: the sum then starts at the base weights and
    # nothing after stage 0 is rounded twice (a sum that starts at stage 0's rounded weights still loses a
    # sub-grid part of every later update).
    first_native = start == 0 and bool(seq) and native_lora(seq[0])
    absorb0 = first_native and len(seq) > 1 and bool(seq[1].get("lora")) and seq[1].get("merge") == "fp32"
    solo0 = first_native and len(seq) == 1
    for i, s in enumerate(seq):
        if s["lora"] and (s.get("merge") == "fp32" or (i == 0 and absorb0)):
            pending.append(s["lora"])
        elif s["lora"]:
            if pending:  # a native stage after fp32 ones: it was merged onto their rounded result
                merge_exact(stack.model, anchor, pending)
                anchor, pending = ({} if keep_anchor else None), []
            if solo0 and keep_anchor:  # keep the base weights so that a following fp32 stage can sum from them
                mods = dict(stack.model.named_modules())
                anchor = {n: mods[n].weight.detach().cpu().clone() for n in lora_factors(s["lora"])}
                pending = [s["lora"]]
            stack.model = PeftModel.from_pretrained(stack.model, s["lora"]).merge_and_unload()
        if s["loreft"]:
            state = torch.load(s["loreft"]["path"], map_location="cpu")
            for item in s["loreft"]["items"]:
                name, layer = item["name"].rsplit(".L", 1)
                cfg = AdapterCfg(
                    kind="loreft",
                    name=name,
                    layers=[int(layer)],
                    rank=item["rank"],
                    positions=item.get("positions", "all"),
                    apply_to_generated=item.get("apply_to_generated", True),
                    trainable=False,
                )
                stack.add_loreft(cfg, state={item["name"]: state[item["name"]]})
    if pending and not solo0:
        merge_exact(stack.model, anchor, pending)
    if keep_anchor and pending:
        stack.anchor, stack.pending = anchor, pending
    stack.needs_anchor = (bool(pending) or solo0) and not keep_anchor
    for p in stack.model.parameters():
        p.requires_grad_(False)
    stack.manifest = list(stages)
    return stack
