import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor

from models.compressor.drawings import DRAWING
from models.compressor.pairs import (
    blind_sight,
    crowd_of,
    measure_sight,
    merge_pairs,
    weight,
)
from models.compressor.tensors import pick
from shared.cameras import Camera
from shared.renderer import SplatTensors, render_colour

BY_VIEWS = "merge by views"
SHRINK = 1.6
VIEWS = 256

Thinned = tuple[SplatTensors, Tensor]
Thinning = Callable[[SplatTensors, list[Camera], int, torch.Generator], Thinned]


def merge_by_views(
    splats: SplatTensors, cameras: list[Camera], count: int, random: torch.Generator
) -> Thinned:
    return merge_pairs(splats, measure_sight(splats, cameras), count, random)


def merge_blindly(
    splats: SplatTensors, _: list[Camera], count: int, random: torch.Generator
) -> Thinned:
    return merge_pairs(splats, blind_sight(splats), count, random)


def with_weights(splats: SplatTensors, cameras: list[Camera]) -> Thinned:
    return splats, weight(crowd_of(splats, measure_sight(splats, cameras)))


def amounts(splats: SplatTensors) -> Tensor:
    return splats.opacities * splats.sizes.prod(1) / splats.sizes.amin(1)


def remove_by_amount(
    splats: SplatTensors, cameras: list[Camera], count: int, _: torch.Generator
) -> Thinned:
    return with_weights(pick(splats, amounts(splats).topk(count).indices), cameras)


def measure_damage(
    splats: SplatTensors, cameras: list[Camera], random: torch.Generator
) -> Tensor:
    damage = torch.zeros_like(splats.opacities)
    opacities = splats.opacities.clone().requires_grad_()
    sizes = splats.sizes.clone().requires_grad_()
    probe = replace(splats, opacities=opacities, sizes=sizes)
    for camera in cameras:
        picture = render_colour(probe, camera, DRAWING)
        signs = torch.empty_like(picture).bernoulli_(generator=random) * 2 - 1
        response = (signs * picture).sum() / math.sqrt(picture.numel())
        by_opacity, by_size = torch.autograd.grad(response, (opacities, sizes))
        damage += (by_opacity * splats.opacities) ** 2
        damage += (by_size * splats.sizes).square().sum(1)
    guess = splats.opacities * amounts(splats)
    is_seen = damage > 0
    scale = damage[is_seen].median() / guess[is_seen].median()
    return torch.where(is_seen, damage, guess * scale / 2)


def remove_by_damage(
    splats: SplatTensors, cameras: list[Camera], count: int, random: torch.Generator
) -> Thinned:
    damage = measure_damage(splats, cameras, random)
    return with_weights(pick(splats, damage.topk(count).indices), cameras)


THINNINGS: dict[str, Thinning] = {
    BY_VIEWS: merge_by_views,
    "merge blindly": merge_blindly,
    "remove by damage": remove_by_damage,
    "remove by amount": remove_by_amount,
}


def steps_down(first: int, last: int) -> list[int]:
    rounds = max(1, math.ceil(math.log(first / last) / math.log(SHRINK)))
    return np.geomspace(first, last, rounds + 1)[1:].round().astype(int).tolist()


def thin_out(
    splats: SplatTensors,
    cameras: list[Camera],
    count: int,
    random: torch.Generator,
    thinning: str,
) -> Thinned:
    parts = max(1, len(cameras) // VIEWS)
    thinned = splats, torch.ones_like(splats.opacities)
    for at, goal in enumerate(steps_down(len(splats.positions), count)):
        views = cameras[at % parts :: parts]
        thinned = THINNINGS[thinning](thinned[0], views, goal, random)
    return thinned
