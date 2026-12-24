import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import modal
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.changes import damage_crop
from models.splat_reader.check_labels import exact_transport
from models.splat_reader.examples import Example, make_example
from models.splat_reader.labels import IMPORTANCE, KINDS, NORMAL, SEEN, Truth
from models.splat_reader.network import READER, Settings
from models.splat_reader.store import BatchReader, StoredScene, join_crops
from models.splat_reader.train import Recipe, Training, train
from shared.checks import Checks
from shared.modal_jobs import Checkpoint

EXACT_ROWS = 300
TINY = Settings(
    widths=(8, 16, 32, 48, 96),
    depths=(1, 1, 1, 2, 1),
    attention_heads=(0, 0, 0, 2, 4),
    up_widths=(16, 16, 32, 48),
    window=256,
    splat_width=32,
)


@dataclass(frozen=True)
class Trial:
    name: str
    settings: Settings
    device: str
    precision: torch.dtype
    steps: int
    splats: int
    stop_at: int
    save_seconds: float


ON_CPU = Trial("cpu", TINY, "cpu", torch.float32, 40, 16_000, 27, 5)
ON_GPU = Trial("cuda", READER, "cuda", torch.float16, 60, 200_000, 41, 3)


def errors(answers: dict[str, Tensor], truth: Truth, core: Tensor) -> dict[str, float]:
    known = truth.known & core[:, None]
    seen, looked_at = known[:, SEEN], known[:, SEEN] & (truth.amount > 0)
    amount = (answers["seen"][:, 0] - truth.amount)[seen].abs()
    distance = (answers["seen"][:, -1] - truth.distance)[looked_at].abs()
    rows = looked_at.nonzero()[:, 0]
    rows = rows[:: len(rows) // EXACT_ROWS + 1]
    shares = answers["seen"][rows, 1:-1].softmax(1)
    turned = exact_transport(shares, truth.directions[rows])
    rank = (answers["importance"] - truth.importance)[known[:, IMPORTANCE]].abs()
    cosine = (F.normalize(answers["normal"]) * truth.normal).sum(1)[known[:, NORMAL]]
    called, kinds = answers["broken"] > 0, known[:, : len(KINDS)]
    broken, good = truth.broken & kinds, ~truth.broken & kinds
    return {
        "seen: amount, log": float(amount.mean()),
        "seen: directions, degrees": math.degrees(float(turned.mean())),
        "seen: distance, %": 100 * math.expm1(float(distance.mean())),
        "importance: rank, % of the scene": 100 * float(rank.mean()),
        "surface: degrees": float(torch.rad2deg(cosine.clamp(-1, 1).acos()).mean()),
        "broken: missed, %": 100 * float((broken & ~called).sum() / broken.sum()),
        "broken: false alarms, %": 100 * float((good & called).sum() / good.sum()),
    }


def best_constants(truth: Truth, core: Tensor) -> dict[str, Tensor]:
    known, count = truth.known & core[:, None], len(core)
    seen = truth[(known[:, SEEN] & (truth.amount > 0)).nonzero()[:, 0]]
    shares = seen.directions.mean(0).clamp(min=1e-12).log()
    row = torch.cat([seen.amount.median()[None], shares, seen.distance.median()[None]])
    return {
        "seen": row.expand(count, -1),
        "importance": truth.importance.median(0).values.expand(count, -1),
        "broken": torch.full((count, len(KINDS)), -1.0, device=core.device),
        "normal": truth.normal[known[:, NORMAL]].mean(0).expand(count, -1),
    }


def fixed_example(
    folder: Path, crops: int, parts: int, count: int, settings: Settings, device: str
) -> Example:
    torch.manual_seed(10)
    scene, chance = StoredScene.open(folder), np.random.default_rng(10)
    batch = join_crops([scene.read_crop(chance, parts, count) for _ in range(crops)])
    return make_example(batch, settings, device, damage_crop, edited=0)


def learn_by_heart(
    title: str,
    example: Example,
    settings: Settings,
    steps: int,
    checkpoint: Checkpoint,
    limits: tuple[float, ...],
    checks: Checks,
) -> None:
    training = Training(settings, Recipe(steps), "cuda", torch.float16)
    started = time.perf_counter()

    def report(step: int, losses: Tensor) -> None:
        if step % (steps // 10) == 0 or step == steps - 1:
            shown = ", ".join(f"{loss:.4f}" for loss in losses.tolist())
            print(f"{title}, step {step}: seen, importance, broken, surface {shown}")

    train(training, lambda _: example, checkpoint, report)
    seconds = time.perf_counter() - started
    with torch.no_grad():
        answers = training.averaged(example.numbers, example.stages)
    before = errors(
        best_constants(example.truth, example.core), example.truth, example.core
    )
    after = errors(answers, example.truth, example.core)
    print(f"| {title}, stand-in labels | best constant answer | after {steps} steps |")
    print("|---|---|---|")
    for name, error in after.items():
        print(f"| {name} | {before[name]:.3g} | {error:.3g} |")
    checks.expect(
        all(error < limit for error, limit in zip(after.values(), limits, strict=True)),
        f"{title}: {len(example.core):,} splats known by heart after {steps} steps "
        f"({seconds:.0f} seconds)",
    )


def learn_stand_ins(
    store: Path, folder: Path, volume: modal.Volume, checks: Checks
) -> None:
    settings = replace(READER, drop_path=0.0)
    for title, crops, parts, count, steps, limits in (
        ("tiny batch", 2, 10, 4_000, 300, (0.05, 5, 5, 3, 5, 5, 1)),
        ("one scene", 1, 1, 200_000, 1500, (0.1, 5, 5, 3, 10, 10, 1)),
    ):
        example = fixed_example(store, crops, parts, count, settings, "cuda")
        checkpoint = Checkpoint(folder / f"{title.replace(' ', '-')}.pt", volume)
        learn_by_heart(title, example, settings, steps, checkpoint, limits, checks)


def learn_in_pieces(
    trial: Trial, store: Path, folder: Path, volume: modal.Volume, stop: bool
) -> int:
    checkpoint = Checkpoint(
        folder / f"{'stopped' if stop else 'whole'}.pt", volume, trial.save_seconds
    )
    is_new = not checkpoint.path.exists()
    reader = BatchReader([store], seed=11, splats=trial.splats)
    training = Training(
        trial.settings, Recipe(trial.steps), trial.device, trial.precision
    )
    first_steps = []

    def example_of(step: int) -> Example:
        first_steps.append(step)
        return make_example(reader(step), trial.settings, trial.device)

    def report(step: int, losses: Tensor) -> None:
        if step % 10 == 0 or step == trial.steps - 1:
            print(step, [round(loss, 5) for loss in losses.tolist()], flush=True)
        if stop and is_new and step == trial.stop_at:
            print(f"the container dies after step {step}", flush=True)
            os._exit(1)

    train(training, example_of, checkpoint, report)
    return first_steps[0]


def all_tensors(state: object) -> list[Tensor]:
    if isinstance(state, Tensor):
        return [state]
    if isinstance(state, dict):
        state = list(state.values())
    if isinstance(state, list | tuple):
        return [tensor for part in state for tensor in all_tensors(part)]
    return []


def compare_runs(trial: Trial, folders: list[Path], start: int, checks: Checks) -> None:
    whole, again, stopped = (
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (
            folders[0] / "whole.pt",
            folders[1] / "whole.pt",
            folders[0] / "stopped.pt",
        )
    )
    checks.expect(
        0 < start <= trial.stop_at and stopped["step"] == trial.steps,
        f"{trial.name}: the container died after step {trial.stop_at}, the next one "
        f"went on with step {start} and finished all {trial.steps}",
    )
    torch.manual_seed(0)
    fresh = Training(trial.settings, Recipe(trial.steps), "cpu").model.state_dict()

    def way(left: dict[str, Tensor], right: dict[str, Tensor]) -> float:
        parts = [
            (left[name] - right[name]).flatten()
            for name in fresh
            if fresh[name].is_floating_point()
        ]
        return float(torch.cat(parts).norm())

    moved = way(whole["model"], fresh)
    gap = way(stopped["model"], whole["model"]) / moved
    usual_gap = way(again["model"], whole["model"]) / moved
    pairs = zip(all_tensors(whole), all_tensors(stopped), strict=True)
    if trial.device == "cpu":
        checks.expect(
            all(torch.equal(left, right) for left, right in pairs) and usual_gap == 0,
            f"{trial.name}: weights, averaged weights and optimizer are the same bit "
            "for bit as without the interruption",
        )
    else:
        checks.expect(
            gap < 2 * usual_gap,
            f"{trial.name}: with the interruption the weights end {gap:.1%} of their "
            f"way apart, two runs without one end {usual_gap:.1%} apart",
        )


def check_interruption(
    trial: Trial, store: Path, folder: Path, volume: modal.Volume, checks: Checks
) -> None:
    if trial.device == "cpu":
        torch.set_num_threads(1)
    folders = [folder / trial.name, folder / f"{trial.name}-again"]
    for place in folders:
        if not (place / "whole.pt").exists():
            learn_in_pieces(trial, store, place, volume, stop=False)
    start = learn_in_pieces(trial, store, folders[0], volume, stop=True)
    compare_runs(trial, folders, start, checks)
