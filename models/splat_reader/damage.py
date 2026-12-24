from dataclasses import replace

import torch
from torch import Tensor

from models.splat_reader.chance import between, chance
from models.splat_reader.grid import LARGEST_CELL, z_code
from models.splat_reader.labels import (
    BLOB,
    FLOATER,
    HOLE,
    KINDS,
    SPIKE,
    Crop,
    mark,
)

LARGEST_GROUP = 50
BLOB_SPLATS = 6
HOLE_EDGE = 3.0
LARGEST_BALL = 0.1


def rows_where(mask: Tensor) -> Tensor:
    return mask.nonzero()[:, 0]


def add_spikes(crop: Crop, good: Tensor) -> Crop:
    share = 10 ** between(-3, -2)
    changed = good & (torch.rand(len(crop), device=good.device) < share)
    growth = 5 + 25 * torch.rand(len(crop), device=good.device)
    log_size = crop.splats.log_size.clone()
    log_size[:, 0] += growth.log() * changed
    return replace(
        crop,
        splats=replace(crop.splats, log_size=log_size),
        truth=mark(crop.truth, changed, SPIKE),
    )


def random_ball(crop: Crop, good: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    tries = torch.randint(len(crop), (16,), device=good.device)
    middle = tries[good[tries].int().argmax()]
    gap = (crop.splats.position - crop.splats.position[middle]).norm(dim=1)
    widest = gap.kthvalue(max(1, int(LARGEST_BALL * len(crop)))).values
    return middle, widest.clamp(max=5 * 4 ** between(0, 1)), gap


def add_blob(crop: Crop, good: Tensor) -> tuple[Crop, Tensor]:
    splats = crop.splats
    middle, radius, gap = random_ball(crop, good)
    inside = gap < radius
    chosen = (torch.rand(len(crop), device=gap.device) * inside).topk(BLOB_SPLATS)
    large = torch.zeros_like(inside)
    large[chosen.indices[chosen.values > 0]] = True
    largest = (radius / 2).log()
    size = splats.log_size[middle].clamp(max=largest)
    size[:2] = largest
    patch = crop[rows_where(inside)].splats
    look = {
        "log_size": size,
        "long_axis": splats.long_axis[middle],
        "short_axis": splats.short_axis[middle],
        "colour": patch.colour.mean(0),
        "shine": patch.shine.mean(0),
    }
    changed = {
        name: torch.where(large[:, None], value, getattr(splats, name))
        for name, value in look.items()
    }
    crop = replace(
        crop,
        splats=replace(splats, **changed),
        truth=mark(crop.truth, large, BLOB),
    )
    rows = rows_where(~inside | large)
    return crop[rows], good[rows]


def add_hole(crop: Crop, good: Tensor) -> tuple[Crop, Tensor]:
    _, radius, gap = random_ball(crop, good)
    edge = (gap >= radius) & (gap < radius + HOLE_EDGE)
    truth = replace(
        crop.truth, broken=crop.truth.broken.clone(), known=crop.truth.known.clone()
    )
    truth.broken[:, HOLE] |= edge
    truth.known[:, HOLE] |= edge
    rows = rows_where(gap >= radius)
    return replace(crop, truth=truth)[rows], good[rows]


def make_floaters(
    crop: Crop, good: Tensor, cameras: Tensor, radius: float, core_radius: float
) -> Crop:
    device, position = good.device, crop.splats.position
    count = len(crop)
    groups = max(1, int(between(0.01, 0.03) * count / ((LARGEST_GROUP + 1) / 2)))
    sizes = torch.randint(1, LARGEST_GROUP + 1, (groups,), device=device)
    group = torch.arange(groups, device=device).repeat_interleave(sizes)
    place = torch.arange(len(group), device=device) - (sizes.cumsum(0) - sizes)[group]
    cells = (position - position.amin(0)).long().clamp(max=LARGEST_CELL)
    curve = z_code(cells).argsort()
    start = torch.randint(count, (groups,), device=device)
    rows = curve[(start[group] + place) % count]

    camera = cameras[torch.randint(len(cameras), (groups,), device=device)]
    towards = camera - position[curve[start]]
    far = towards.norm(dim=1)
    shift = (5 * 40 ** torch.rand(groups, device=device)).minimum(0.9 * far)
    moved = position[rows] + (towards * (shift / far)[:, None])[group]
    distance = moved.norm(dim=1)
    usable = rows_where(good[rows] & (distance < radius))
    rows, group = rows[usable], group[usable]

    opacity = 0.05 + 0.75 * torch.rand(groups, device=device)
    growth = (1 + 4 * torch.rand(groups, device=device)).log()
    floaters = crop[rows]
    splats = replace(
        floaters.splats,
        position=moved[usable],
        opacity_logit=opacity.logit()[group],
        log_size=floaters.splats.log_size + growth[group][:, None],
    )
    everything = torch.ones(len(rows), dtype=torch.bool, device=device)
    return Crop(
        splats,
        mark(floaters.truth, everything, FLOATER),
        distance[usable] < core_radius,
    )


def add_damage(crop: Crop, cameras: Tensor, radius: float, core_radius: float) -> Crop:
    truth = crop.truth
    good = truth.known[:, : len(KINDS)].all(1) & ~truth.broken.any(1)
    floaters = make_floaters(crop, good, cameras, radius, core_radius)
    crop = add_spikes(crop, good)
    for add_patch in (add_blob, add_blob, add_hole, add_hole):
        if chance(0.5):
            crop, good = add_patch(crop, good)
    return Crop.join([crop, floaters])
