import math
from dataclasses import replace

import torch
from torch import Tensor

from models.compressor.drawings import DRAWING
from models.compressor.sog import Packed, with_cheapest_turns
from shared.cameras import Camera
from shared.renderer import SplatTensors, render_colour

ROW = 64
SPLATS_PER_ENTRY = 32
MOST_ENTRIES = 65536


def measure_outlook(splats: SplatTensors, cameras: list[Camera]) -> Tensor:
    colours = torch.zeros_like(splats.harmonics, requires_grad=True)
    plain = replace(splats, harmonics=colours)
    total = torch.zeros_like(colours[..., 0])
    for camera in cameras:
        red = render_colour(plain, camera, DRAWING)[..., 0]
        (slope,) = torch.autograd.grad(red.sum(), colours)
        total += slope[..., 0]
    return total[:, 1:] / total[:, :1].clamp_min(1e-12)


def nearest_entries(values: Tensor, entries: Tensor) -> Tensor:
    bias = -entries.square().sum(1)[None].half() / 2
    turned = entries.T.half()
    rows = max(1, (1 << 29) // len(entries))
    return torch.cat(
        [
            torch.addmm(bias, part.half(), turned).argmax(1)
            for part in values.split(rows)
        ]
    )


def means_of(values: Tensor, weights: Tensor, labels: Tensor, count: int) -> Tensor:
    mass = torch.zeros(count, device=values.device).index_add_(0, labels, weights)
    total = torch.zeros(count, values.shape[1], device=values.device)
    total.index_add_(0, labels, weights[:, None] * values)
    return total / mass.clamp_min(1e-30)[:, None]


def cluster(
    values: Tensor,
    weights: Tensor,
    count: int,
    random: torch.Generator,
    epochs: int = 3,
    parts: int = 16,
) -> tuple[Tensor, Tensor]:
    device = values.device
    entries = values[torch.multinomial(weights, count, generator=random)]
    labels = torch.zeros(len(values), dtype=torch.int64, device=device)
    is_counted = torch.zeros_like(weights)
    mass = torch.zeros(count, device=device)
    total = torch.zeros_like(entries)
    for _ in range(epochs):
        order = torch.randperm(len(values), generator=random, device=device)
        for rows in order.chunk(parts):
            part, share = values[rows], weights[rows]
            old, new = labels[rows], nearest_entries(part, entries)
            gone = share * is_counted[rows]
            mass.index_add_(0, old, -gone).index_add_(0, new, share)
            total.index_add_(0, old, -gone[:, None] * part)
            total.index_add_(0, new, share[:, None] * part)
            labels[rows], is_counted[rows] = new, 1
            is_used = mass > 1e-6 * share.mean()
            entries = torch.where(
                is_used[:, None], total / mass.clamp_min(1e-30)[:, None], entries
            )
    return entries, nearest_entries(values, entries)


def pack(
    splats: SplatTensors, weights: Tensor, outlook: Tensor, random: torch.Generator
) -> Packed:
    side = splats.harmonics[:, 1:]
    wanted = ROW * math.ceil(len(side) / SPLATS_PER_ENTRY / ROW)
    entries = min(MOST_ENTRIES, len(side), wanted)
    points, weights = side.flatten(1), weights + 1e-3 * weights.mean()
    _, labels = cluster(points, weights, entries, random)
    palette = means_of(points, weights, labels, entries).unflatten(1, side.shape[1:])
    return with_cheapest_turns(
        Packed(
            splats.positions,
            splats.sizes.clamp_min(1e-7).log(),
            splats.rotations,
            splats.opacities,
            splats.harmonics[:, 0]
            + (outlook[..., None] * (side - palette[labels])).sum(1),
            palette,
            labels,
            splats.trained_with,
        )
    )
