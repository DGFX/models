import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import Self

import torch
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.grid import (
    Neighbours,
    Stage,
    build_stages,
    neighbour_table,
    z_code,
)
from models.splat_reader.network import Settings

BASE_COLOUR = 0.28209479177387814
SMALLEST_LOG_SIZE = -30.0
NEIGHBOUR = 8
CURVES = 4
CURVE_REACH = 8
CURVE_CELLS = 2**19
KNOTS = 4097
CROP_STEP = 1000.0
ANSWERED, CUT_AWAY, BROKEN_NUMBERS = range(3)


@dataclass(frozen=True)
class Rows:
    def __getitem__(self, rows: Tensor | slice) -> Self:
        return type(self)(*(getattr(self, part.name)[rows] for part in fields(self)))

    def __len__(self) -> int:
        return len(getattr(self, fields(self)[0].name))

    def to(self, device: str) -> Self:
        return type(self)(
            *(getattr(self, part.name).to(device) for part in fields(self))
        )

    @classmethod
    def join(cls, parts: Sequence[Self]) -> Self:
        columns = []
        for part in fields(cls):
            values = [getattr(rows, part.name) for rows in parts]
            is_group = isinstance(values[0], Rows)
            columns.append(values[0].join(values) if is_group else torch.cat(values))
        return cls(*columns)


@dataclass(frozen=True)
class Splats(Rows):
    position: Tensor
    log_size: Tensor
    long_axis: Tensor
    short_axis: Tensor
    opacity_logit: Tensor
    colour: Tensor
    shine: Tensor

    @property
    def opacity(self) -> Tensor:
        return self.opacity_logit.sigmoid()

    @property
    def shape(self) -> Tensor:
        volume = self.log_size.sum(1)
        elongation = self.log_size[:, 0] - self.log_size[:, 1]
        return torch.stack([self.opacity, volume, elongation], 1)


@dataclass(frozen=True)
class Scene:
    splats: Splats
    rows: Tensor
    states: Tensor
    distance: Tensor
    knots: Tensor
    centre: Tensor
    unit: float


def turned_axes(rotation: Tensor) -> Tensor:
    w, x, y, z = F.normalize(rotation, dim=-1).unbind(-1)
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
        (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)),
    )
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


def with_axes(
    position: Tensor,
    log_size: Tensor,
    rotation: Tensor,
    opacity_logit: Tensor,
    colour: Tensor,
    shine: Tensor,
) -> Splats:
    order = log_size.argsort(dim=1, descending=True, stable=True)
    ends = order[:, [0, 2], None].expand(-1, -1, 3)
    long_axis, short_axis = turned_axes(rotation).gather(1, ends).unbind(1)
    return Splats(
        position,
        log_size.gather(1, order),
        long_axis,
        short_axis,
        opacity_logit,
        colour,
        shine,
    )


def shine_by_degree(harmonics: Tensor) -> Tensor:
    energy = harmonics.square().sum(2)
    degrees = [energy[:, 1:4], energy[:, 4:9], energy[:, 9:16]]
    return torch.stack([degree.sum(1) for degree in degrees], 1).log1p()


def full_log_size(log_size: Tensor) -> Tensor:
    sizes = log_size.new_full((len(log_size), 3), SMALLEST_LOG_SIZE).float()
    sizes[:, : log_size.shape[1]] = log_size.float().clamp(min=SMALLEST_LOG_SIZE)
    return sizes


def is_broken(
    position: Tensor,
    log_size: Tensor,
    rotation: Tensor,
    opacity: Tensor,
    harmonics: Tensor,
) -> Tensor:
    return (
        ~position.isfinite().all(1)
        | log_size.isnan().any(1)
        | log_size.isposinf().any(1)
        | ~rotation.isfinite().all(1)
        | (rotation == 0).all(1)
        | opacity.isnan()
        | ~harmonics.flatten(1).isfinite().all(1)
    )


def inside_box(position: Tensor) -> Tensor:
    last = len(position) - 1
    ordered = position.sort(0).values
    low, high = ordered[round(0.001 * last)], ordered[round(0.999 * last)]
    margin = 0.05 * (high - low)
    return ((position >= low - margin) & (position <= high + margin)).all(1)


def neighbour_distance(position: Tensor, crops: Tensor) -> Tensor:
    count = len(position)
    centre = (position.amin(0) + position.amax(0)) / 2
    span = (position - centre).norm(dim=1).amax().clamp(min=1e-30)
    generator = torch.Generator().manual_seed(8)
    turns = turned_axes(torch.randn(CURVES, 4, generator=generator))
    found, places = [], []
    for turn in turns.to(position.device):
        cells = ((position - centre) @ turn / span + 1) * (CURVE_CELLS / 2 - 1)
        order = torch.argsort(crops << 57 | z_code(cells.long()))
        points, owners = position[order], crops[order]
        earlier = [place[order] for place in places]
        gaps = position.new_full((2 * CURVE_REACH, count), torch.inf)
        for step in range(1, CURVE_REACH + 1):
            gap = torch.linalg.vector_norm(points[step:] - points[:-step], dim=1)
            repeated = owners[step:] != owners[:-step]
            for place in earlier:
                repeated |= (place[step:] - place[:-step]).abs() <= CURVE_REACH
            gap.masked_fill_(repeated, torch.inf)
            gaps[2 * step - 2, :-step] = gap
            gaps[2 * step - 1, step:] = gap
        place = torch.empty_like(order)
        place[order] = torch.arange(count, device=position.device)
        places.append(place)
        found.append(gaps[:, place])
    nearest = torch.cat(found).kthvalue(NEIGHBOUR, dim=0).values
    return nearest.masked_fill(nearest.isinf(), 0)


def scene_unit(distance: Tensor, opacity: Tensor) -> float:
    usable = distance[distance > 0]
    if len(distance) >= 50_000:
        usable = distance[(opacity > 0.1) & (distance > 0)]
    return float(usable.median()) if len(usable) else 1.0


def scene_knots(shape: Tensor) -> Tensor:
    picks = torch.linspace(
        0, len(shape) - 1, KNOTS, device=shape.device, dtype=torch.float64
    )
    return shape.sort(0).values[picks.round().long()].T.contiguous()


def scene_rank(shape: Tensor, crops: Tensor, knots: Tensor) -> Tensor:
    crop_shift = CROP_STEP * torch.arange(
        len(knots), device=knots.device, dtype=torch.float64
    )
    ranks = []
    for values, table in zip(shape.unbind(1), knots.unbind(1), strict=True):
        table = (table.double() + crop_shift[:, None]).flatten()
        wanted = values.double() + crop_shift[crops]
        first = torch.searchsorted(table, wanted)
        last = torch.searchsorted(table, wanted, right=True) - 1
        low = table[last.clamp(min=0)]
        high = table[first.clamp(max=len(table) - 1)]
        between = ((wanted - low) / (high - low).clamp(min=1e-30)).clamp(0, 1)
        place = torch.where(last >= first, (first + last) / 2, last + between)
        ranks.append((place - crops * KNOTS).clamp(0, KNOTS - 1) / (KNOTS - 1))
    return torch.stack(ranks, 1).float()


def outer_product(axis: Tensor) -> Tensor:
    x, y, z = axis.unbind(1)
    return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z], 1)


def voxel_cells(position: Tensor, crops: Tensor) -> tuple[Tensor, Tensor]:
    low = position.new_full((int(crops.max()) + 1, 3), torch.inf)
    low = low.scatter_reduce(0, crops[:, None].expand_as(position), position, "amin")
    place = position - low[crops]
    cells = place.floor()
    return cells.long(), place - cells - 0.5


def input_numbers(
    splats: Splats, offset: Tensor, distance: Tensor, crowd: Tensor, ranks: Tensor
) -> Tensor:
    longest, middle, shortest = splats.log_size.unbind(1)
    return torch.cat(
        [
            offset,
            splats.log_size.clamp(-6, 6) / 3,
            outer_product(splats.long_axis) * (1 - (middle - longest).exp())[:, None],
            outer_product(splats.short_axis) * (1 - (shortest - middle).exp())[:, None],
            splats.opacity[:, None],
            splats.opacity_logit.clamp(-8, 8)[:, None] / 4,
            splats.colour.clamp(-0.5, 1.5),
            splats.shine,
            (splats.shine > 0).any(1, keepdim=True).float(),
            distance.clamp(min=0.01).log()[:, None],
            crowd.log()[:, None],
            ranks,
        ],
        1,
    )


def in_units(splats: Splats, unit: float) -> Splats:
    return replace(
        splats,
        position=splats.position / unit,
        log_size=splats.log_size - math.log(unit),
    )


def read_scene(
    position: Tensor,
    log_size: Tensor,
    rotation: Tensor,
    opacity: Tensor,
    harmonics: Tensor,
) -> Scene:
    broken = is_broken(position, log_size, rotation, opacity, harmonics)
    rows = (~broken).nonzero()[:, 0]
    centre = position[rows].double().median(0).values
    own = (position[rows].double() - centre).float()
    inside = inside_box(own)
    rows, own = rows[inside], own[inside]
    states = torch.full_like(broken, CUT_AWAY, dtype=torch.uint8)
    states[broken], states[rows] = BROKEN_NUMBERS, ANSWERED
    splats = with_axes(
        own,
        full_log_size(log_size[rows]),
        rotation[rows].float(),
        opacity[rows].float().clamp(0, 1).logit(),
        0.5 + BASE_COLOUR * harmonics[rows, 0].float(),
        shine_by_degree(harmonics[rows].float()),
    )
    distance = neighbour_distance(own, torch.zeros_like(rows))
    unit = scene_unit(distance, splats.opacity)
    splats = in_units(splats, unit)
    knots = scene_knots(splats.shape)
    return Scene(splats, rows, states, distance / unit, knots, centre, unit)


def prepare(
    splats: Splats,
    crops: Tensor,
    distance: Tensor,
    knots: Tensor,
    settings: Settings,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours] = neighbour_table,
) -> tuple[Tensor, tuple[Stage, ...]]:
    cells, offset = voxel_cells(splats.position, crops)
    stages = build_stages(
        cells, crops, settings.attends, settings.window, find_neighbours
    )
    voxels = stages[0].parents
    crowd = torch.bincount(voxels)[voxels]
    ranks = scene_rank(splats.shape, crops, knots)
    return input_numbers(splats, offset, distance, crowd, ranks), stages
