"""Where a camera could stand: free random places, rings around single objects."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from shared.camera_picker.looks import upright_directions
from shared.camera_picker.space import Space, Surface

RING_DIRECTIONS = 24
RING_PITCHES = (10, 30, 55)
FREE_SHARE = 0.75
MOST_OBJECTS = 5
OBJECT_CELLS = 64
ABOVE_FLOOR = 1.5
NEAREST, FARTHEST = 1.0, 2.5


@dataclass(frozen=True)
class Target:
    """Something to look at from all sides: a single object or a region."""

    centre: torch.Tensor
    radius: float


def random_places(space: Space, count: int, generator: torch.Generator) -> torch.Tensor:
    cells = space.open.flatten().nonzero()[:, 0]
    if len(cells) == 0:
        return torch.zeros((0, 3), device="cuda")
    chosen = torch.randint(len(cells), (count,), generator=generator).cuda()
    offsets = torch.rand((count, 3), generator=generator).cuda() - 0.5
    return space.grid.centres_of(cells[chosen]) + offsets * space.grid.cell


def places_near(
    space: Space,
    places: torch.Tensor,
    reach: float,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    chosen = torch.randint(len(places), (count,), generator=generator).cuda()
    steps = torch.randn((count, 3), generator=generator).cuda() * reach
    moved = places[chosen] + steps
    return moved[space.is_free(moved)]


def places_around(
    space: Space,
    target: Target,
    half_view: float,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Free random places from which the whole target fits into the picture."""
    away = torch.randn((count, 3), generator=generator).cuda()
    away = torch.nn.functional.normalize(away, dim=1)
    times = torch.rand((count, 1), generator=generator).cuda()
    times = NEAREST + (FARTHEST - NEAREST) * times
    places = target.centre + away * times * target.radius / math.sin(half_view)
    free = space.is_free(places)
    return places[free & space.can_see(places, target.centre, target.radius)]


def without_floor(surface: Surface, up: torch.Tensor) -> np.ndarray:
    """The solid cells above the height at which most of the surface lies."""
    cells = surface.solid.flatten().nonzero()[:, 0]
    heights = surface.grid.centres_of(cells) @ up / surface.grid.cell
    floor = heights.round().long().mode().values
    above = torch.zeros_like(surface.solid).flatten()
    above[cells[heights > floor + ABOVE_FLOOR]] = True
    return above.reshape(surface.solid.shape).cpu().numpy()


def groups_above_floor(surface: Surface, up: torch.Tensor) -> list[Target]:
    groups, _ = ndimage.label(without_floor(surface, up), np.ones((3, 3, 3)))
    sizes = np.bincount(groups.ravel())
    sizes[0] = 0
    targets = []
    for group in np.argsort(-sizes, kind="stable")[: 4 * MOST_OBJECTS]:
        if sizes[group] < OBJECT_CELLS:
            break
        cells = torch.from_numpy(np.flatnonzero(groups == group)).cuda()
        points = surface.grid.centres_of(cells)
        centre = (points.amin(0) + points.amax(0)) / 2
        targets.append(Target(centre, (points - centre).norm(dim=1).max().item()))
    return targets


def ring(
    target: Target, pitch: float, distance: float, up: torch.Tensor
) -> torch.Tensor:
    yaws = torch.arange(RING_DIRECTIONS, device="cuda") * 2 * math.pi / RING_DIRECTIONS
    away = upright_directions(up, yaws, torch.full_like(yaws, math.radians(pitch)))
    return target.centre + away * distance


def rings(
    space: Space, surface: Surface, up: torch.Tensor, half_view: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Places around everything that stands free, and the point each one looks at."""
    places, aims = [torch.zeros((0, 3), device="cuda")], []
    for target in groups_above_floor(surface, up):
        distance = 1.1 * target.radius / math.sin(half_view)
        circles = [ring(target, pitch, distance, up) for pitch in RING_PITCHES]
        free = [
            space.is_free(circle) & space.can_see(circle, target.centre, target.radius)
            for circle in circles
        ]
        if free[1].float().mean() < FREE_SHARE:
            continue
        places += [circle[usable] for circle, usable in zip(circles, free, strict=True)]
        aims.append(target.centre.expand(sum(map(len, places[-3:])), 3))
        if len(aims) == MOST_OBJECTS:
            break
    return torch.cat(places), torch.cat([*aims, places[0]])
