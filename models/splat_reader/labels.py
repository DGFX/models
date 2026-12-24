import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from models.splat_reader.inputs import Rows, Splats, in_units

KINDS = ("floater", "spike", "blob", "next to a hole")
FLOATER, SPIKE, BLOB, HOLE = range(len(KINDS))
SEEN, IMPORTANCE, NORMAL = 4, 5, 6
KNOWN = 7
DIRECTIONS = 64
SPHERE_SAMPLES = 4096


@dataclass(frozen=True)
class Truth(Rows):
    amount: Tensor
    distance: Tensor
    directions: Tensor
    importance: Tensor
    normal: Tensor
    broken: Tensor
    known: Tensor


@dataclass(frozen=True)
class Crop(Rows):
    splats: Splats
    truth: Truth
    core: Tensor


def sphere_points(count: int, device: torch.device) -> Tensor:
    place = torch.arange(count, device=device, dtype=torch.float64)
    height = 1 - (2 * place + 1) / count
    angle = place * math.pi * (3 - math.sqrt(5))
    flat = (1 - height.square()).sqrt()
    return torch.stack([flat * angle.cos(), flat * angle.sin(), height], 1).float()


def direction_bin(directions: Tensor) -> Tensor:
    return (directions @ sphere_points(DIRECTIONS, directions.device).T).argmax(-1)


def direction_turn(turn: Tensor) -> Tensor:
    points = sphere_points(SPHERE_SAMPLES, turn.device)
    pairs = DIRECTIONS * direction_bin(points) + direction_bin(points @ turn.T)
    shared = torch.bincount(pairs, minlength=DIRECTIONS**2).view(DIRECTIONS, -1)
    return shared / shared.sum(1, keepdim=True)


def turn_crop(crop: Crop, turn: Tensor) -> Crop:
    splats, truth = crop.splats, crop.truth
    return replace(
        crop,
        splats=replace(
            splats,
            position=splats.position @ turn.T,
            long_axis=splats.long_axis @ turn.T,
            short_axis=splats.short_axis @ turn.T,
        ),
        truth=replace(
            truth,
            directions=truth.directions @ direction_turn(turn),
            normal=truth.normal @ turn.T,
        ),
    )


def crop_in_units(crop: Crop, unit: float) -> Crop:
    truth = replace(crop.truth, distance=crop.truth.distance - math.log(unit))
    return replace(crop, splats=in_units(crop.splats, unit), truth=truth)


def surely_good(splats: Splats, amount: Tensor) -> Tensor:
    elongation = splats.log_size[:, 0] - splats.log_size[:, 1]
    return (amount > math.log(2)) & (elongation <= math.log(10))


def mark(truth: Truth, changed: Tensor, kind: int) -> Truth:
    only = torch.arange(KNOWN, device=changed.device) == kind
    return replace(
        truth,
        known=torch.where(changed[:, None], only, truth.known),
        broken=torch.where(changed[:, None], only[: len(KINDS)], truth.broken),
    )
