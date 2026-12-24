"""Finds out from a finished splat alone where to stand to record the whole place."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from shared.camera_picker.choose import MOST_CAMERAS, exchange, greedy
from shared.camera_picker.coverage import LOOKS, Choice, Coverage, Sightings
from shared.camera_picker.looks import Frame, frame_of, frame_of_camera
from shared.camera_picker.panorama import Panoramas, Rays, look_around, panorama_rays
from shared.camera_picker.places import (
    Target,
    places_around,
    places_near,
    random_places,
    rings,
)
from shared.camera_picker.sight import (
    Candidates,
    bad_around,
    bad_shares,
    clear_rays,
    joined,
    looks_around,
    looks_at,
    seen_from,
)
from shared.camera_picker.space import (
    Surface,
    grid_of,
    sorted_axes,
    space_of,
    surface_of,
    usable_rows,
)
from shared.camera_picker.up import Up, find_up
from shared.cameras import Camera
from shared.drawing import CardSplats, camera_tensors, to_card
from shared.splats import POSITION, Splat

SAMPLE = 2**20
SIZES_TO_SURFACE = 100
BOX_SHARES = (0.02, 0.98)
MARGIN = 0.05
FIRST_PLACES = 1000
MORE_PLACES = 250
MORE_ROUNDS = 4
STEP = 0.5
MOST_BAD = 0.05
WORSE_THAN_BEST = 0.1
BEST_PLACES = 0.01
CELLS_PER_DISTANCE = 16
CELLS_PER_TARGET = 8
SURROUNDINGS = 3
MOST_SURFACE_CELLS = 2**25
WORTH_STEPS = 1000
SURE = 0.5
FEW_PLACES = 50
MUCH_HIDDEN = 0.5
MOSTLY_COVERED = 0.9


@dataclass(frozen=True)
class Box:
    low: tuple[float, float, float]
    high: tuple[float, float, float]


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


def splats_in(splat: Splat, region: Box | np.ndarray) -> np.ndarray:
    if isinstance(region, Box):
        positions = splat.columns(POSITION)
        return ((positions >= region.low) & (positions <= region.high)).all(1)
    inside = np.zeros(len(splat), bool)
    inside[region] = True
    return inside


def quantiles(values: torch.Tensor, shares: Sequence[float]) -> torch.Tensor:
    """Column by column, from evenly spaced rows when there are very many."""
    sample = values[:: len(values) // SAMPLE + 1].float()
    return sample.quantile(sample.new_tensor(shares), dim=0)


def box_around(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    low, high = quantiles(positions, BOX_SHARES)
    margin = MARGIN * (high - low)
    return low - margin, high + margin


def target_of(positions: torch.Tensor) -> Target:
    low, high = quantiles(positions, BOX_SHARES)
    centre = (low + high) / 2
    distances = (positions - centre).norm(dim=1, keepdim=True)
    return Target(centre, quantiles(distances, BOX_SHARES)[1].item())


class Scout:
    """Goes to places and keeps those from which some picture is worth taking.

    Where nobody stood with a camera, most of what lies around is broken, even when
    one of the pictures looks fine. So the whole surroundings of a place count too,
    measured against the best places of the same splat.
    """

    def __init__(self, splats: CardSplats, frame: Frame, rays: Rays) -> None:
        self.splats = splats
        self.frame = frame
        self.rays = rays
        self.visited = 0
        self.most_bad = MOST_BAD
        self.most_bad_around = WORSE_THAN_BEST

    def visit(self, places: torch.Tensor, turns: torch.Tensor) -> Candidates:
        return self.judge(look_around(self.splats, places, self.rays), turns)

    def judge(self, panoramas: Panoramas, turns: torch.Tensor) -> Candidates:
        around = bad_around(panoramas, self.rays)
        bad = bad_shares(panoramas, self.rays, turns, self.frame)
        if not self.visited:
            signs = torch.stack([bad.amin(1), around], 1)
            [[best, best_around]] = quantiles(signs, [BEST_PLACES]).tolist()
            self.most_bad = max(MOST_BAD, best)
            self.most_bad_around = WORSE_THAN_BEST + best_around
        self.visited += len(panoramas)
        usable = torch.zeros((len(turns), LOOKS), dtype=torch.bool, device="cuda")
        usable[:, : bad.shape[1]] = bad <= self.most_bad
        usable[around > self.most_bad_around] = False
        candidates = Candidates(panoramas, turns.expand(-1, LOOKS, -1, -1), usable)
        return candidates[usable.any(1).nonzero()[:, 0]]


def usual_distance(candidates: Candidates, rays: Rays, up: torch.Tensor) -> float:
    """How far away most of what lies below the horizon is."""
    down = rays.towards @ up < 0
    distances = candidates.panoramas.distance[:, down]
    return distances[clear_rays(candidates.panoramas)[:, down]].median().item()


def surface_around(
    candidates: Candidates,
    splats: CardSplats,
    distance: float,
    target: Target | None,
    worth: torch.Tensor | None,
) -> Surface:
    places = candidates.panoramas.places
    reach = SURROUNDINGS * distance
    cell = distance / CELLS_PER_DISTANCE
    if target is not None:
        cell = min(cell, target.radius / CELLS_PER_TARGET)
    low, high = places.amin(0) - reach, places.amax(0) + reach
    return surface_of(splats, grid_of(low, high, cell, MOST_SURFACE_CELLS), worth)


def standing(cameras: Sequence[Camera], splats: CardSplats, rays: Rays) -> Candidates:
    """The cameras that exist already, as places with a single look."""
    poses = camera_tensors(cameras)[0]
    turns = poses[:, :3, :3]
    places = -torch.einsum("nji,nj->ni", turns, poses[:, :3, 3])
    usable = torch.zeros((len(cameras), LOOKS), dtype=torch.bool, device="cuda")
    usable[:, 0] = True
    return Candidates(
        look_around(splats, places, rays),
        turns[:, None].expand(-1, LOOKS, -1, -1),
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


def camera_at(
    candidates: Candidates, choice: Choice, frame: Frame, name: str
) -> Camera:
    place, look = choice
    turn = candidates.turns[place, look].cpu().double().numpy()
    left, _, right = np.linalg.svd(turn)
    pose = np.eye(4)
    pose[:3, :3] = left @ right
    position = candidates.panoramas.places[place].cpu().double().numpy()
    pose[:3, 3] = -pose[:3, :3] @ position
    return Camera(
        name,
        frame.width,
        frame.height,
        (frame.focal, frame.focal),
        (frame.width / 2, frame.height / 2),
        pose,
    )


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


def warnings_about_file(left_out: int, up: Up) -> Iterator[str]:
    if left_out:
        yield f"{left_out} splats are invisible or hold broken numbers. They were left out."
    if up.certainty < SURE:
        yield (
            "The up direction is a guess: "
            f"only {up.certainty:.0%} of the evidence speaks for it."
        )


def warnings_about_places(scout: Scout, usable: int) -> Iterator[str]:
    if scout.most_bad > MOST_BAD:
        yield (
            "Nearly every place in this splat shows broken pictures. "
            f"Up to {scout.most_bad:.0%} of a picture may be broken."
        )
    if usable < FEW_PLACES:
        yield (
            f"Only {usable} of {scout.visited} places show a clean picture, "
            "so there was little to choose from."
        )


def warnings_about_surface(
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
    frame, rays = frame_of(size, field_of_view), panorama_rays()
    everything = to_card(splat)
    rows = usable_rows(everything)
    splats = everything[rows]
    worth = torch.ones(len(splat)) if weights is None else torch.from_numpy(weights)
    target = None
    if region is not None:
        inside = torch.from_numpy(splats_in(splat, region))
        worth = worth * inside
        target = target_of(splats.positions[inside.cuda()[rows]])
    worth = worth.float().cuda()[rows]
    usual = SIZES_TO_SURFACE * sorted_axes(splats)[1][:, :2].prod(1).sqrt().median()
    space = space_of(splats, *box_around(splats.positions), usual.item())
    if target is None:
        places = random_places(space, FIRST_PLACES, generator)
    else:
        places = places_around(space, target, frame.half_view, FIRST_PLACES, generator)
    panoramas = look_around(splats, places, rays)
    up = find_up(splats, panoramas, rays)

    def turns_at(places: torch.Tensor) -> torch.Tensor:
        if target is None:
            return looks_around(len(places), up.direction, generator)
        return looks_at(places, target.centre.expand_as(places), up.direction)

    scout = Scout(splats, frame, rays)
    found = [scout.judge(panoramas, turns_at(places))]
    del panoramas
    for _ in range(MORE_ROUNDS):
        good = torch.cat([part.panoramas.places for part in found])
        near = places_near(space, good, STEP * usual.item(), MORE_PLACES, generator)
        found.append(scout.visit(near, turns_at(near)))
    candidates = joined(found)
    distance = usual_distance(candidates, rays, up.direction)
    surface = surface_around(candidates, splats, distance, target, worth)
    if target is None:
        places, aims = rings(space, surface, up.direction, frame.half_view)
        if len(places):
            circles = scout.visit(places, looks_at(places, aims, up.direction))
            candidates = joined([candidates, circles])
    allowed = candidates.usable
    frames = [frame] * len(candidates)
    if existing:
        candidates = joined([candidates, standing(existing, splats, rays)])
        nothing = torch.zeros((len(existing), LOOKS), dtype=torch.bool, device="cuda")
        allowed = torch.cat([allowed, nothing])
        frames += [frame_of_camera(camera) for camera in existing]
    coverage = coverage_of(candidates, frames, rays, surface)
    for place in range(len(frames) - len(existing), len(frames)):
        coverage.add((place, 0))
    chosen = exchange(coverage, allowed, greedy(coverage, allowed, count))
    ordered, surface_shares, direction_shares = in_best_order(coverage, chosen)
    warnings = [
        *warnings_about_file(len(splat) - len(splats), up),
        *warnings_about_places(scout, len(allowed) - len(existing)),
        *warnings_about_surface(coverage, surface, surface_shares, count),
    ]
    return Picked(
        tuple(
            camera_at(candidates, choice, frame, f"{number:04}.png")
            for number, choice in enumerate(ordered, 1)
        ),
        surface_shares,
        direction_shares,
        up.direction.cpu().numpy(),
        up.certainty,
        tuple(warnings),
    )
