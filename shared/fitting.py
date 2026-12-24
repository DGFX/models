import hashlib
import math
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, NamedTuple

import numpy as np
import torch
from gsplat.init_utils import knn_scale_init
from gsplat.strategy import DefaultStrategy, MCMCStrategy, Strategy
from PIL import Image
from torch import Tensor
from torch.nn.functional import conv2d

from shared.cameras import Camera
from shared.modal_jobs import Checkpoint
from shared.renderer import RASTERIZERS, SplatTensors, seen_by, to_tensors
from shared.splats import (
    BASE_COLOUR,
    FLAT_WAVE,
    POSITION,
    ROTATION,
    SIZE,
    Splat,
    build_splat,
)

PUBLISHED_STEPS = 30_000
PUBLISHED_REACH = 1.35
SEED = 42
VALUES = {
    "positions": ("means",),
    "sizes": ("scales",),
    "rotations": ("quats",),
    "opacities": ("opacities",),
    "harmonics": ("sh0", "shN"),
}


class FitError(Exception):
    pass


@dataclass(frozen=True)
class FitPhoto:
    picture: np.ndarray
    camera: Camera
    weight: float = 1
    mask: np.ndarray | None = None


class Rule(NamedTuple):
    rate: float
    to_trained: Callable[[Tensor], Tensor]
    to_drawn: Callable[[Tensor], Tensor]


def unchanged(values: Tensor) -> Tensor:
    return values


RULES = {
    "means": Rule(1.6e-4, unchanged, unchanged),
    "scales": Rule(5e-3, torch.log, torch.exp),
    "quats": Rule(1e-3, unchanged, unchanged),
    "opacities": Rule(5e-2, partial(torch.logit, eps=1e-6), torch.sigmoid),
    "sh0": Rule(2.5e-3, unchanged, unchanged),
    "shN": Rule(2.5e-3 / 20, unchanged, unchanged),
}


def read_photos(folder: Path, cameras: Mapping[str, Camera]) -> list[FitPhoto]:
    def read(name: str) -> FitPhoto:
        with Image.open(folder / name) as picture:
            return FitPhoto(np.asarray(picture.convert("RGB")), cameras[name])

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(read, cameras))


def splat_from_points(
    positions: np.ndarray, colours: np.ndarray, max_splats: int | None = None
) -> Splat:
    random = np.random.default_rng(SEED)
    if max_splats is not None and len(positions) > max_splats:
        chosen = random.choice(len(positions), max_splats, replace=False)
        positions, colours = positions[chosen], colours[chosen]
    count = len(positions)
    if count < 4:
        raise FitError(f"A fit needs at least 4 points to start from, not {count}.")
    opacity, share_of_gap = (0.1, 1) if max_splats is None else (0.5, 0.1)
    places = torch.tensor(positions, dtype=torch.float32, device="cuda")
    log_sizes = knn_scale_init(places).cpu().numpy() + math.log(share_of_gap)
    harmonics = np.zeros((count, 16, 3))
    harmonics[:, 0] = (colours / 255 - 0.5) / FLAT_WAVE
    return build_splat(
        positions,
        np.repeat(log_sizes[:, None], 3, axis=1),
        random.random((count, 4)),
        np.full(count, math.log(opacity / (1 - opacity))),
        harmonics,
    )


def problems(
    photos: Sequence[FitPhoto],
    start: Splat,
    max_splats: int | None,
    frozen: np.ndarray,
    trained: Collection[str],
) -> Iterator[str]:
    if not photos:
        yield "There are no photos to fit."
    for photo in photos:
        name, size = photo.camera.name, (photo.camera.height, photo.camera.width)
        if photo.picture.shape != (*size, 3) or photo.picture.dtype != np.uint8:
            yield (
                f"The photo {name} must have {size[1]} x {size[0]} pixels like its "
                "camera, and three colours of 8 bits."
            )
        if not 0 < photo.weight < math.inf:
            yield f"The weight of the photo {name} must be a number above 0."
        if photo.mask is not None and (
            photo.mask.shape != size or photo.mask.dtype != bool or not photo.mask.any()
        ):
            yield (
                f"The mask of the photo {name} must have one true or false for each "
                "pixel, and at least one true."
            )
    if not trained or not set(trained) <= set(VALUES):
        yield f"`trained` must name some of these: {', '.join(VALUES)}."
    if start.drawing not in (None, *RASTERIZERS):
        yield (
            f"The start has the drawing setting {start.drawing!r}. We can train only "
            f"with {' and '.join(RASTERIZERS)}."
        )
    if frozen.shape != (len(start),) or frozen.dtype != bool:
        yield "`frozen` must have one true or false for each splat of the start."
    if max_splats is not None and len(start) > max_splats:
        yield f"The start has {len(start):,} splats. The limit is {max_splats:,}."
    if max_splats is None and frozen.any() and set(trained) == set(VALUES):
        yield "A fit that adds splats beside frozen ones needs a limit, `max_splats`."


def reach_of(photos: Sequence[FitPhoto], positions: np.ndarray) -> float:
    eyes = np.stack([photo.camera.position for photo in photos])
    middle = eyes.mean(axis=0)
    farthest_eye = np.linalg.norm(eyes - middle, axis=1).max()
    typical_depth = np.median(np.linalg.norm(positions - middle, axis=1))
    return float(max(1.1 * farthest_eye, 0.5 * typical_depth))


def smooth(pictures: Tensor) -> Tensor:
    distances = torch.arange(-5, 6, device=pictures.device)
    window = torch.exp(-(distances**2) / (2 * 1.5**2))
    window = (window / window.sum()).reshape(1, 1, -1, 1)
    down = conv2d(pictures[:, None], window, padding=(5, 0))
    return conv2d(down, window.transpose(2, 3), padding=(0, 5))[:, 0]


def similarity(ours: Tensor, truth: Tensor) -> Tensor:
    parts = torch.cat([ours, truth, ours**2, truth**2, ours * truth])
    our_mean, true_mean, our_square, true_square, product = smooth(parts).chunk(5)
    squares = our_mean**2 + true_mean**2
    variances = our_square + true_square - squares
    covariance = product - our_mean * true_mean
    return ((2 * our_mean * true_mean + 0.01**2) * (2 * covariance + 0.03**2)) / (
        (squares + 0.01**2) * (variances + 0.03**2)
    )


def photo_loss(ours: Tensor, photo: FitPhoto) -> Tensor:
    ours = ours.permute(2, 0, 1)
    truth = torch.tensor(photo.picture, device=ours.device).permute(2, 0, 1) / 255
    if photo.mask is None:
        errors = 0.8 * (ours - truth).abs() + 0.2 * (1 - similarity(ours, truth))
        return errors.mean()
    inside = torch.tensor(photo.mask, device=ours.device)
    ours, truth = ours * inside, truth * inside
    errors = 0.8 * (ours - truth).abs() + 0.2 * (1 - similarity(ours, truth))
    return errors[:, inside].mean()


def drawn_values(splat: SplatTensors, rows: np.ndarray) -> dict[str, Tensor]:
    chosen = torch.from_numpy(rows).to(splat.positions.device)
    values = {
        "means": splat.positions[chosen],
        "scales": splat.sizes[chosen],
        "quats": splat.rotations[chosen],
        "opacities": splat.opacities[chosen],
        "sh0": splat.harmonics[chosen, :1],
    }
    if splat.harmonics.shape[1] > 1:
        values["shN"] = splat.harmonics[chosen, 1:]
    return values


def fingerprint(photos: Sequence[FitPhoto], start: Splat, *settings: object) -> str:
    digest = hashlib.sha256(repr(settings).encode())
    digest.update(start.table.tobytes())
    for photo in photos:
        camera = photo.camera
        digest.update(repr((camera.focal, camera.centre, photo.weight)).encode())
        for part in (camera.world_to_camera, photo.picture, photo.mask):
            digest.update(b"none" if part is None else part.tobytes())
    return digest.hexdigest()


def growth(
    steps: int, reach: float, max_new: int | None
) -> tuple[Strategy, dict[str, Any]]:
    share = steps / PUBLISHED_STEPS
    schedule = {
        "refine_start_iter": round(500 * share),
        "refine_every": max(1, round(100 * share)),
    }
    if max_new is None:
        strategy = DefaultStrategy(
            **schedule,
            refine_stop_iter=round(15_000 * share),
            reset_every=max(1, round(3000 * share)),
        )
        return strategy, strategy.initialize_state(scene_scale=reach)
    strategy = MCMCStrategy(
        **schedule,
        refine_stop_iter=round(25_000 * share),
        cap_max=max_new,
        noise_lr=5e5 * (PUBLISHED_REACH / reach) ** 2,
    )
    return strategy, strategy.initialize_state()


class Fit:
    def __init__(
        self,
        photos: Sequence[FitPhoto],
        start: Splat,
        *,
        steps: int = PUBLISHED_STEPS,
        max_splats: int | None = None,
        frozen: np.ndarray | None = None,
        trained: Collection[str] = tuple(VALUES),
        checkpoint: Checkpoint | None = None,
    ) -> None:
        frozen = np.zeros(len(start), bool) if frozen is None else frozen
        for problem in problems(photos, start, max_splats, frozen, trained):
            raise FitError(problem)
        self.photos = photos
        self.start = start
        self.steps = steps
        self.checkpoint = checkpoint
        self.step = 0
        self.mean_weight = fmean(photo.weight for photo in photos)
        self.keeps_number = set(trained) != set(VALUES)

        splat = to_tensors(start)
        self.drawing = splat.trained_with
        self.is_free = ~frozen & (splat.sizes > 0).all(1).cpu().numpy()
        self.is_kept = ~self.is_free if self.keeps_number else frozen
        fewest = 1 if self.keeps_number or max_splats is None else 20
        if self.is_free.sum() < fewest:
            raise FitError(
                f"Only {self.is_free.sum()} splats may change. This fit needs at "
                f"least {fewest}."
            )
        self.reach = reach_of(photos, splat.positions[self.is_free].cpu().numpy())
        self.kept = drawn_values(splat, self.is_kept)
        self.known = drawn_values(splat, self.is_free)
        self.highest_degree = math.isqrt(splat.harmonics.shape[1]) - 1
        self.starts_flat = not splat.harmonics[:, 1:].any()
        self.use(
            {
                name: RULES[name].to_trained(self.known.pop(name))
                for value in VALUES
                if value in trained
                for name in VALUES[value]
                if name in self.known
            }
        )
        if self.keeps_number:
            self.strategy, self.state = Strategy(), {}
        else:
            max_new = None if max_splats is None else max_splats - self.is_kept.sum()
            self.strategy, self.state = growth(steps, self.reach, max_new)
        if checkpoint is not None:
            self.inputs = fingerprint(
                photos, start, steps, max_splats, frozen.tobytes(), sorted(trained)
            )
            if checkpoint.path.exists():
                self.resume(checkpoint.path)
        torch.manual_seed(SEED + self.step)

    def __len__(self) -> int:
        return int(self.is_kept.sum()) + len(next(iter(self.trained.values())))

    def use(self, values: Mapping[str, Tensor]) -> None:
        self.trained = {
            name: torch.nn.Parameter(tensor) for name, tensor in values.items()
        }
        self.optimisers = {
            name: torch.optim.Adam(
                [parameter], lr=RULES[name].rate, eps=1e-15, fused=True
            )
            for name, parameter in self.trained.items()
        }

    def write_state(self, path: Path) -> None:
        saved = {
            "inputs": self.inputs,
            "step": self.step,
            "state": self.state,
            "values": {name: values.data for name, values in self.trained.items()},
            "optimisers": {
                name: optimiser.state_dict()
                for name, optimiser in self.optimisers.items()
            },
        }
        torch.save(saved, path)

    def resume(self, path: Path) -> None:
        saved = torch.load(path, map_location="cuda", weights_only=True)
        if saved["inputs"] != self.inputs:
            raise FitError(
                f"{path.name} was saved by a fit with other photos, another start or "
                "other settings. Remove it or use another name."
            )
        self.step = saved["step"]
        self.state = saved["state"]
        self.use(saved["values"])
        for name, optimiser in self.optimisers.items():
            optimiser.load_state_dict(saved["optimisers"][name])

    def draw(self, camera: Camera) -> tuple[Tensor, dict[str, Any]]:
        shown = self.known | {
            name: RULES[name].to_drawn(values) for name, values in self.trained.items()
        }
        if self.is_kept.any():
            shown = {
                name: torch.cat([self.kept[name], values])
                for name, values in shown.items()
            }
        degree = self.highest_degree
        if self.starts_flat:
            degree = min(degree, self.step * PUBLISHED_STEPS // self.steps // 1000)
        pictures, _, info = RASTERIZERS[self.drawing](
            shown["means"],
            shown["quats"],
            shown["scales"],
            shown["opacities"],
            torch.cat([shown[name] for name in ("sh0", "shN") if name in shown], dim=1),
            **seen_by(camera, shown["means"]),
            sh_degree=degree,
            packed=False,
        )
        return pictures[0], info

    def train_step(self) -> Tensor:
        epoch, turn = divmod(self.step, len(self.photos))
        order = np.random.default_rng((SEED, epoch)).permutation(len(self.photos))
        photo = self.photos[order[turn]]
        rate = RULES["means"].rate * self.reach * 0.01 ** (self.step / self.steps)
        if "means" in self.optimisers:
            self.optimisers["means"].param_groups[0]["lr"] = rate

        picture, info = self.draw(photo.camera)
        loss = photo.weight / self.mean_weight * photo_loss(picture, photo)
        has_limit = isinstance(self.strategy, MCMCStrategy)
        if has_limit:
            sizes = self.trained["scales"].exp() * PUBLISHED_REACH / self.reach
            opacities = self.trained["opacities"].sigmoid()
            loss = loss + 0.01 * (sizes.mean() + opacities.mean())

        situation = (self.trained, self.optimisers, self.state, self.step, info)
        self.strategy.step_pre_backward(*situation)
        loss.backward()
        for optimiser in self.optimisers.values():
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        self.strategy.step_post_backward(
            *situation, **({"lr": rate} if has_limit else {})
        )
        return loss.detach()

    def train(self, until: int | None = None) -> None:
        last = self.steps if until is None else min(until, self.steps)
        started = time.monotonic()
        while self.step < last:
            loss = self.train_step()
            self.step += 1
            if self.step % 1000 == 0 or self.step == last:
                print(
                    f"step {self.step:,} of {self.steps:,}: {len(self):,} splats, "
                    f"loss {loss.item():.4f}, "
                    f"{(time.monotonic() - started) / 60:.1f} minutes",
                    flush=True,
                )
            if self.checkpoint is not None:
                self.checkpoint.save_when_due(self.write_state)

    def splat(self) -> Splat:
        start = self.start.table
        if self.keeps_number:
            rows = start[self.is_free]
        else:
            rows = np.zeros(len(self) - self.is_kept.sum(), start.dtype)
        columns = {
            "means": POSITION,
            "scales": SIZE,
            "quats": ROTATION,
            "sh0": BASE_COLOUR,
            "shN": self.start.view_colour,
        }
        for name, parameter in self.trained.items():
            values = parameter.detach().cpu()
            if name == "opacities":
                for column, numbers in (
                    ("opacity", values),
                    ("opacity_linear", values.sigmoid()),
                ):
                    if column in self.start.names:
                        rows[column] = numbers.numpy()
                continue
            if values.ndim == 3:
                values = values.transpose(1, 2).flatten(1)
            for index, column in enumerate(columns[name]):
                rows[column] = values[:, index].numpy()
        if self.keeps_number:
            table = start.copy()
            table[self.is_free] = rows
        else:
            table = np.concatenate([start[self.is_kept], rows])
        return Splat(table, self.start.notes).with_drawing(self.drawing)
