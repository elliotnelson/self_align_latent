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
    InterventionContext,
    InterventionSet,
    LoReFT,
    find_decoder_layers,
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

    tok = AutoTokenizer.from_pretrained(cfg.name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(cfg: ModelCfg):
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": _DTYPES[cfg.dtype]}
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
    model.to(pick_device(cfg.device))
    model.config.use_cache = True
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

    # ------------------------------------------------------------------ building

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def d_model(self) -> int:
        return self.model.config.hidden_size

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

    def add_adapters(self, cfgs: list[AdapterCfg]) -> None:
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

    def finish_stage(self, stage_name: str, out_dir: Path, merge_lora: bool) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        entry: dict = {"stage": stage_name, "lora": None, "lora_merged": False, "loreft": None, "full": None}
        if self.lora_cfgs:
            self.model.save_pretrained(out_dir / "lora")
            entry["lora"] = str(out_dir / "lora")
            if merge_lora:
                self.model = self.model.merge_and_unload()
                entry["lora_merged"] = True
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
            json.dumps({"model": self.model_cfg.__dict__, "stages": self.manifest}, indent=2)
        )


def new_stack(model_cfg: ModelCfg) -> ModelStack:
    return ModelStack(model_cfg=model_cfg, model=load_base_model(model_cfg), tokenizer=load_tokenizer(model_cfg))


def load_stack(stage_dir: str | Path, model_cfg: Optional[ModelCfg] = None) -> ModelStack:
    """Rebuild the model as it was at the end of a saved stage (all LoRA merged, LoReFT frozen)."""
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
    for s in stages[start:]:
        if s["lora"]:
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
    for p in stack.model.parameters():
        p.requires_grad_(False)
    stack.manifest = list(stages)
    return stack
