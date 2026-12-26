import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.ndimage import median_filter
from torch import Tensor
from torch.nn.functional import normalize

from models.compressor.tensors import coverage
from shared.cameras import Camera
from shared.renderer import SplatTensors

CELLS = 96
MARGIN = 0.1
LOWEST = 2
CENTRES = 256
RINGS = 64
RING = 8
PICTURE = 800
PROBE = 48
SPARSE = 16


@dataclass(frozen=True)
class Room:
    low: Tensor
    cell: float
    up: Tensor
    filled: Tensor
    places: Tensor

    def points_in(self, cells: Tensor, random: torch.Generator) -> Tensor:
        jitter = torch.rand(cells.shape, generator=random, device=cells.device)
        return self.low + (cells + jitter) * self.cell

    def can_stand_at(self, points: Tensor) -> Tensor:
        cells = ((points - self.low) / self.cell).floor().long()
        shape = torch.tensor(self.places.shape, device=points.device)
        is_inside = ((cells >= 0) & (cells < shape)).all(1)
        x, y, z = torch.minimum(cells.clamp(min=0), shape - 1).unbind(1)
        return is_inside & (self.places[x, y, z] > 0)

    def draw_places(self, count: int, random: torch.Generator) -> Tensor:
        flat = torch.multinomial(self.places.flatten(), count, generator=random)
        cells = torch.stack(torch.unravel_index(flat, self.places.shape), dim=1)
        return self.points_in(cells, random)


def find_ground(columns: np.ndarray) -> tuple[np.ndarray, float]:
    is_used = columns.any(-1)
    first = columns.argmax(-1)
    first = np.where(is_used, first, np.median(first[is_used]))
    level = median_filter(first, size=5)
    return level, float((np.abs(first - level) <= 1)[is_used].mean())


def places_to_stand(columns: np.ndarray, level: np.ndarray) -> np.ndarray:
    heights = np.arange(columns.shape[-1]) - level[..., None]
    is_above = heights >= LOWEST
    is_open = is_above & ~np.logical_or.accumulate(columns & is_above, axis=-1)
    is_open &= columns.any(-1, keepdims=True)
    shares = np.where(is_open, 1 / heights.clip(LOWEST), 0)
    return shares / shares.sum(-1, keepdims=True).clip(1e-9)


def measure_room(splats: SplatTensors) -> Room:
    solid = splats.opacities > 0.1
    positions = splats.positions[solid]
    inner_low, inner_high = positions[:: len(positions) // 10**7 + 1].quantile(
        torch.tensor([0.05, 0.95], device=positions.device), dim=0
    )
    margin = MARGIN * (inner_high - inner_low)
    low, size = inner_low - margin, inner_high - inner_low + 2 * margin
    cell = float(size.max()) / CELLS
    shape = (size / cell).ceil().long()
    cells = ((positions - low) / cell).floor().long()
    is_inside = ((cells >= 0) & (cells < shape)).all(1)
    x, y, z = cells[is_inside].unbind(1)
    mass = torch.bincount(
        (x * shape[1] + y) * shape[2] + z,
        weights=splats.opacities[solid][is_inside],
        minlength=int(shape.prod()),
    ).reshape(*shape.tolist())

    axis = int(size.argmin())
    upward = np.moveaxis((mass > 1).cpu().numpy(), axis, -1)
    sides = {1: upward, -1: upward[..., ::-1]}
    grounds = {sign: find_ground(columns) for sign, columns in sides.items()}
    sign = max(grounds, key=lambda side: grounds[side][1])
    shares = places_to_stand(sides[sign], grounds[sign][0])[..., ::sign]
    places = torch.from_numpy(np.moveaxis(shares, -1, axis).astype(np.float32))
    for side, rim in enumerate((margin / cell).ceil().int().tolist()):
        if side != axis:
            line = places.movedim(side, 0)
            line[:rim], line[len(line) - rim :] = 0, 0
    up = torch.zeros(3, device=low.device)
    up[axis] = sign
    return Room(low, cell, up, (mass > 1).nonzero(), places.to(low.device))


def look_at(centres: Tensor, targets: Tensor, up: Tensor, size: int) -> list[Camera]:
    forward = normalize(targets - centres, dim=1)
    right = normalize(torch.linalg.cross(forward, up.expand_as(forward)), dim=1)
    down = torch.linalg.cross(forward, right)
    turn = torch.stack([right, down, forward], dim=1)
    matrices = torch.eye(4, device=centres.device).repeat(len(centres), 1, 1)
    matrices[:, :3, :3] = turn
    matrices[:, :3, 3] = -(turn @ centres[:, :, None])[..., 0]
    half = (size / 2, size / 2)
    return [
        Camera("", size, size, half, half, matrix)
        for matrix in matrices.double().cpu().numpy()
    ]


@torch.no_grad()
def covered_around(splats: SplatTensors, centres: Tensor, up: Tensor) -> Tensor:
    rows = torch.arange(0, len(splats.positions), SPARSE, device=centres.device)
    shades = splats.pick(rows)
    shades = replace(shades, sizes=shades.sizes * SPARSE**0.5)
    sides = torch.eye(3, device=centres.device)[up == 0]
    shares = [
        torch.stack(
            [
                coverage(shades, camera).mean()
                for camera in look_at(centres, centres + side, up, PROBE)
            ]
        )
        for side in torch.cat([sides, -sides])
    ]
    return torch.stack(shares).mean(0)


@torch.no_grad()
def pick_cameras(
    splats: SplatTensors, room: Room, count: int, random: torch.Generator
) -> list[Camera]:
    device = splats.positions.device

    def draw_surfaces(number: int) -> Tensor:
        rows = torch.randint(
            len(room.filled), (number,), generator=random, device=device
        )
        return room.points_in(room.filled[rows], random)

    middles = draw_surfaces(RINGS)
    angles = torch.arange(RING, device=device) / RING * 2 * math.pi
    offsets = torch.zeros(RINGS, RING, 3, device=device)
    offsets[..., room.up == 0] = torch.stack([angles.cos(), angles.sin()], dim=1)
    rise = torch.rand(RINGS, 1, 1, generator=random, device=device) - 0.5
    radii = 2 + 8 * torch.rand(RINGS, 1, 1, generator=random, device=device)
    offsets = (offsets + rise * room.up) * radii * room.cell
    ring_centres = (middles[:, None] + offsets).flatten(0, 1)
    ring_targets = middles.repeat_interleave(RING, dim=0)
    is_open = room.can_stand_at(ring_centres)
    ring_centres, ring_targets = ring_centres[is_open], ring_targets[is_open]

    free_centres = room.draw_places(CENTRES, random)
    shares = covered_around(splats, torch.cat([free_centres, ring_centres]), room.up)
    is_inside = shares >= 0.9 * shares[:CENTRES].quantile(0.9)
    free_centres = free_centres[is_inside[:CENTRES]]
    ring_centres = ring_centres[is_inside[CENTRES:]]
    ring_targets = ring_targets[is_inside[CENTRES:]]

    rows = torch.randint(
        len(free_centres), (8 * count,), generator=random, device=device
    )
    centres, targets = free_centres[rows], draw_surfaces(8 * count)
    away = targets - centres
    distance = away.norm(dim=1)
    is_level = (away @ room.up).abs() < 0.7 * distance
    is_near = (distance > 2 * room.cell) & (distance < CELLS / 2 * room.cell)
    chosen = (is_level & is_near).nonzero()[:, 0]
    ring_share = min(len(ring_centres), count // 4)
    chosen = chosen[: count - ring_share]
    return look_at(
        torch.cat([centres[chosen], ring_centres[:ring_share]]),
        torch.cat([targets[chosen], ring_targets[:ring_share]]),
        room.up,
        PICTURE,
    )
