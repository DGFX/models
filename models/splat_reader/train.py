import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from models.splat_reader.examples import Example
from models.splat_reader.losses import HEADS, head_losses
from models.splat_reader.network import Settings, SplatReader
from shared.modal_jobs import Checkpoint

LOSS_MEMORY = 0.99
SMALLEST_USUAL_LOSS = 0.01
SEED_STEP = 1_000_003


@dataclass(frozen=True)
class Recipe:
    steps: int
    learning_rate: float = 1e-3
    warm_up: float = 0.05
    weight_decay: float = 0.05
    longest_gradient: float = 5.0
    average: float = 0.9995
    seed: int = 0

    def rate(self, step: int) -> float:
        warm_up = max(1, round(self.warm_up * self.steps))
        if step < warm_up:
            return self.learning_rate * (step + 1) / warm_up
        done = (step - warm_up) / (self.steps - warm_up)
        return self.learning_rate * (1 + math.cos(math.pi * done)) / 2


class Training:
    def __init__(
        self,
        settings: Settings,
        recipe: Recipe,
        device: str,
        precision: torch.dtype = torch.float32,
    ) -> None:
        torch.manual_seed(recipe.seed)
        self.recipe = recipe
        self.device = device
        self.precision = precision
        self.model = SplatReader(settings).to(device)
        self.averaged = SplatReader(settings).to(device).requires_grad_(False).eval()
        self.averaged.load_state_dict(self.model.state_dict())
        weights = list(self.model.parameters())
        groups = [
            {"params": [part for part in weights if part.dim() > 1]},
            {"params": [part for part in weights if part.dim() < 2], "weight_decay": 0},
        ]
        self.optimizer = torch.optim.AdamW(
            groups, weight_decay=recipe.weight_decay, fused=True
        )
        self.scaler = torch.amp.GradScaler(device, enabled=precision == torch.float16)
        self.usual_losses = torch.zeros(len(HEADS), device=device)
        self.step = 0

    def learn(self, example: Example) -> Tensor:
        for group in self.optimizer.param_groups:
            group["lr"] = self.recipe.rate(self.step)
        mixed = self.precision != torch.float32
        with torch.autocast(self.device, self.precision, enabled=mixed):
            answers = self.model(example.numbers, example.stages)
        losses = head_losses(answers, example.truth, example.crops, example.core)
        self.follow_losses(losses.detach())
        self.optimizer.zero_grad()
        total = (losses / self.usual_losses.clamp(min=SMALLEST_USUAL_LOSS)).sum()
        self.scaler.scale(total).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.recipe.longest_gradient
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        self.follow_weights()
        return losses.detach()

    def follow_losses(self, losses: Tensor) -> None:
        followed = losses.lerp(self.usual_losses, LOSS_MEMORY)
        followed = torch.where(self.usual_losses == 0, losses, followed)
        self.usual_losses = torch.where(losses == 0, self.usual_losses, followed)

    def follow_weights(self) -> None:
        memory = min(self.recipe.average, (1 + self.step) / (10 + self.step))
        pairs = zip(
            self.averaged.state_dict().values(),
            self.model.state_dict().values(),
            strict=True,
        )
        averaged, newest = zip(
            *(pair for pair in pairs if pair[0].is_floating_point()), strict=True
        )
        torch._foreach_lerp_(averaged, newest, 1 - memory)

    def state(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "model": self.model.state_dict(),
            "averaged": self.averaged.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "usual_losses": self.usual_losses,
        }

    def load(self, state: dict[str, Any]) -> None:
        self.step = state["step"]
        self.model.load_state_dict(state["model"])
        self.averaged.load_state_dict(state["averaged"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.usual_losses = state["usual_losses"]


def train(
    training: Training,
    make_example: Callable[[int], Example],
    checkpoint: Checkpoint,
    report: Callable[[int, Tensor], object],
) -> None:
    if checkpoint.path.exists():
        state = torch.load(
            checkpoint.path, map_location=training.device, weights_only=True
        )
        training.load(state)
    recipe = training.recipe
    while training.step < recipe.steps:
        torch.manual_seed(recipe.seed * SEED_STEP + training.step)
        losses = training.learn(make_example(training.step))
        checkpoint.save_when_due(lambda path: torch.save(training.state(), path))
        report(training.step, losses)
    checkpoint.save(lambda path: torch.save(training.state(), path))
