"""A teacher that lags the student in weight space (enact ``anchor: slow``; notes/results/E47.md).

The frame passes (good / bad) can be computed by the model being trained (``anchor: current``), by the stage-initial
model (``anchor: theta0``), or by a model in between. Here that is the student's own base weights with a second,
slower copy of the stage's LoRA:

    average   avg <- decay * avg + (1 - decay) * student     after every optimizer step, on the LoRA factors A and B
    teacher   LoRA factors (avg A, scale * avg B), i.e. the update B A scaled by ``scale``

``decay`` alone is a lag: the teacher follows the student about decay / (1 - decay) steps behind and catches up when
training stops moving. ``scale`` alone is an interpolation between the stage-initial model (0) and the student (1)
that never catches up. decay 0 and scale 1 is ``current``; scale 0 is ``theta0``. Averaging A and B separately is not
exactly averaging the product B A; within a stage A stays close to its initial value, so the difference is small."""

from __future__ import annotations

import contextlib
from typing import Iterator

import torch


class SlowTeacher:
    def __init__(self, stack, decay: float, scale: float):
        if not 0.0 <= decay < 1.0 or not 0.0 <= scale <= 1.0:
            raise ValueError(f"slow teacher: need 0 <= decay < 1 and 0 <= scale <= 1, got {decay}, {scale}")
        if stack.full_ft or any(it.trainable for it in stack.interventions.items):
            raise NotImplementedError("the slow teacher follows a LoRA only (no full fine-tuning, no trainable LoReFT)")
        named = [(n, p) for n, p in stack.model.named_parameters() if "lora_" in n and p.requires_grad]
        if not named or not all("lora_A" in n or "lora_B" in n for n, _ in named):
            raise ValueError("the slow teacher needs a trainable LoRA made of lora_A / lora_B factors")
        self.decay, self.scale = decay, scale
        self.params = [p for _, p in named]
        self.is_b = ["lora_B" in n for n, _ in named]
        self.avg = [p.detach().clone() for p in self.params]
        self.step = 0  # optimizer steps the average has seen

    @torch.no_grad()
    def follow(self, step: int) -> None:
        """Call with the number of optimizer steps taken so far; averages once per step (repeat calls do nothing)."""
        if step == self.step:
            return
        if step != self.step + 1:
            raise RuntimeError(f"slow teacher: went from step {self.step} to {step}; it must be updated every step")
        for t, p in zip(self.avg, self.params):
            t.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        self.step = step

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        """Run the model with the teacher's LoRA. For passes without gradient only."""
        if torch.is_grad_enabled():
            raise RuntimeError("slow teacher: use inside torch.no_grad()")
        kept = [p.data for p in self.params]
        try:
            for p, t, b in zip(self.params, self.avg, self.is_b):
                p.data = t * self.scale if b else t
            yield
        finally:
            for p, d in zip(self.params, kept):
                p.data = d
