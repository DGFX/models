"""Finds out from a finished splat alone where to stand to record the whole place."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from shared.camera_picker.choose import MOST_CAMERAS, exchange, greedy
from shared.camera_picker.coverage import LOOKS, Choice, Coverage, Sightings
from shared.camera_picker.explore import Box, Explored, explore
from shared.camera_picker.looks import Frame, camera_at, frame_of, frame_of_camera
from shared.camera_picker.panorama import Rays, look_around
from shared.camera_picker.sight import Candidates, joined, seen_from
from shared.camera_picker.space import Surface
from shared.cameras import Camera
from shared.renderer import SplatTensors
from shared.splats import Splat

WORTH_STEPS = 1000
MUCH_HIDDEN = 0.5
MOSTLY_COVERED = 0.9


@dataclass(frozen=True)
class Picked:
    """The cameras in the order in which they were chosen.

    The two shares grow with every camera. `surface` is the share of the surface that
    is seen at all, `directions` the share of all pairs of surface and direction.
    """

    cameras: tuple[Camera, ...]
    surface: np.ndarray
    directions: np.ndarray
    up: np.ndarray
    up_certainty: float
    warnings: tuple[str, ...]


def standing(cameras: Sequence[Camera], splats: SplatTensors, rays: Rays) -> Candidates:
    """The cameras that exist already, as places with a single look."""
    turns = np.stack([camera.world_to_camera[:3, :3] for camera in cameras])
    places = np.stack([camera.position for camera in cameras])
    usable = torch.zeros((len(cameras), LOOKS), dtype=torch.bool, device="cuda")
    usable[:, 0] = True
    return Candidates(
        look_around(splats, splats.positions.new_tensor(places), rays),
        splats.positions.new_tensor(turns)[:, None].expand(-1, LOOKS, -1, -1),
        usable,
    )


def worth_of_cells(surface: Surface) -> torch.Tensor:
    worth = (surface.worth * surface.solid).flatten()
    return (worth / worth.max() * WORTH_STEPS).round().long()


def coverage_of(
    candidates: Candidates, frames: Sequence[Frame], rays: Rays, surface: Surface
) -> Coverage:
    rows = [
        seen_from(candidates, number, rays, frame, surface)
        for number, frame in enumerate(frames)
    ]
    return Coverage(Sightings.joined(rows), worth_of_cells(surface), len(candidates))


def in_best_order(
    coverage: Coverage, chosen: Sequence[Choice]
) -> tuple[list[Choice], np.ndarray, np.ndarray]:
    """The chosen cameras, the most useful first, and what is covered after each."""
    only = torch.zeros_like(coverage.gain, dtype=torch.bool)
    for choice in chosen:
        coverage.remove(choice)
        only[choice] = True
    coverage.want(1)
    ordered = greedy(coverage, only, len(chosen))
    for choice in ordered:
        coverage.remove(choice)
    shares = []
    for choice in ordered:
        coverage.add(choice)
        shares.append((coverage.surface_share(), coverage.direction_share()))
    surface, directions = np.array(shares).reshape(-1, 2).T
    return ordered, surface, directions


def warnings_about(
    coverage: Coverage, surface: Surface, covered: np.ndarray, count: int | None
) -> Iterator[str]:
    whole = worth_of_cells(surface).sum()
    hidden = 1 - int(coverage.worth_of_cell.sum()) / max(int(whole), 1)
    if hidden > MUCH_HIDDEN:
        yield (
            f"{hidden:.0%} of the surface is out of sight of every clean place: "
            "hidden, too far away or never photographed."
        )
    if count is None and len(covered) == MOST_CAMERAS:
        yield f"Stopped at {MOST_CAMERAS} cameras, although more would still help."
    if count is not None and covered[-1] < MOSTLY_COVERED:
        yield (
            f"{count} cameras show {covered[-1]:.0%} of the surface "
            "that can be seen. More cameras would show more."
        )


def choose(
    found: Explored, count: int | None, existing: Sequence[Camera] = ()
) -> Picked:
    candidates, allowed = found.candidates, found.candidates.usable
    frames = [found.frame] * len(candidates)
    if existing:
        there = standing(existing, found.splats, found.rays)
        candidates = joined([candidates, there])
        allowed = torch.cat([allowed, torch.zeros_like(there.usable)])
        frames += [frame_of_camera(camera) for camera in existing]
    coverage = coverage_of(candidates, frames, found.rays, found.surface)
    for place in range(len(found.candidates), len(candidates)):
        coverage.add((place, 0))
    chosen = exchange(coverage, allowed, greedy(coverage, allowed, count))
    ordered, surface, directions = in_best_order(coverage, chosen)
    return Picked(
        tuple(
            camera_at(
                found.frame,
                candidates.panoramas.places[place],
                candidates.turns[place, look],
                f"{number:04}.png",
            )
            for number, (place, look) in enumerate(ordered, 1)
        ),
        surface,
        directions,
        found.up.direction.cpu().numpy(),
        found.up.certainty,
        (*found.warnings, *warnings_about(coverage, found.surface, surface, count)),
    )


@torch.no_grad()
def pick_cameras(
    splat: Splat,
    count: int | None = None,
    size: tuple[int, int] = (1024, 768),
    field_of_view: float = 75,
    region: Box | np.ndarray | None = None,
    existing: Sequence[Camera] = (),
    weights: np.ndarray | None = None,
    seed: int = 0,
) -> Picked:
    """Picks `count` cameras, or as many as it takes until more add almost nothing."""
    generator = torch.Generator().manual_seed(seed)
    frame = frame_of(size, field_of_view)
    return choose(explore(splat, frame, region, weights, generator), count, existing)
