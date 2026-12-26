"""Goes through a splat and finds the places from which it is worth recording."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from shared.camera_picker.coverage import LOOKS
from shared.camera_picker.looks import Frame
from shared.camera_picker.panorama import Panoramas, Rays, look_around, panorama_rays
from shared.camera_picker.places import (
    Target,
    places_around,
    places_near,
    random_places,
    rings,
)
from shared.camera_picker.sight import (
    LEAST_SHOWN,
    Candidates,
    clear_rays,
    joined,
    looks_around,
    looks_at,
    missing_shares,
    picture_faults,
    times_seen,
    whole_rays,
)
from shared.camera_picker.space import (
    Space,
    Surface,
    grid_of,
    sorted_axes,
    space_of,
    surface_of,
)
from shared.camera_picker.up import Up, find_up
from shared.renderer import SplatTensors, to_tensors
from shared.splats import POSITION, Splat

INVISIBLE = 1 / 255
SAMPLE = 2**20
SIZES_TO_SURFACE = 100
BOX_SHARES = (0.02, 0.98)
MARGIN = 0.05
FIRST_PLACES = 1000
MORE_PLACES = 250
MORE_ROUNDS = 4
STEP = 0.5
WITNESSES = 3
BEST_SHARE = 0.01
WORSE_THAN_BEST = 0.1
TIMES_SHARPEST = 1.5
NOBODY_SEES = 0.005
MOST_BLUR = 1.0
MOST_BROKEN = 0.1
CELLS_PER_DISTANCE = 16
CELLS_PER_TARGET = 8
SURROUNDINGS = 3
MOST_SURFACE_CELLS = 2**25
SURE = 0.5
MUCH_MISSING = 0.2
BLURRY = 0.2
FEW_PLACES = 50


class CameraPickerError(Exception):
    pass


@dataclass(frozen=True)
class Box:
    low: tuple[float, float, float]
    high: tuple[float, float, float]


@dataclass(frozen=True)
class Explored:
    """The places that are worth recording from, and the surface that there is to see."""

    splats: SplatTensors
    frame: Frame
    rays: Rays
    up: Up
    space: Space
    candidates: Candidates
    surface: Surface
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


def best_of(faults: torch.Tensor) -> float:
    """What only one in a hundred is better than."""
    return quantiles(faults[:, None], [BEST_SHARE]).item()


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

    Where nobody stood with a camera, much of what lies below the horizon is broken or
    not there, even when one of the pictures looks fine. So the places come first that
    are nearly as good there as the best ones of the same splat. All others count when
    several of these see them, which leaves out what lies under the floor. A picture is
    worth taking when it is nearly as sharp as the sharpest ones from the best places.
    """

    def __init__(
        self,
        splats: SplatTensors,
        frame: Frame,
        rays: Rays,
        up: torch.Tensor,
    ) -> None:
        self.splats = splats
        self.frame = frame
        self.rays = rays
        self.below = rays.below(up)
        self.visited = 0
        self.good: Panoramas
        self.least_missing: float
        self.sharpest: float
        self.most_blur: float
        self.most_broken: float

    def start(
        self, panoramas: Panoramas, turns: torch.Tensor, least_shown: float
    ) -> Candidates:
        """Learns from the first places how good this splat can look."""
        self.visited = len(panoramas)
        missing = missing_shares(panoramas, self.below)
        self.least_missing = best_of(missing)
        good = missing <= WORSE_THAN_BEST + self.least_missing
        self.good = panoramas[good.nonzero()[:, 0]]
        blur, broken = self.faults(panoramas, turns, least_shown)
        self.sharpest = best_of(blur[good].flatten())
        self.most_blur = min(TIMES_SHARPEST * self.sharpest + NOBODY_SEES, MOST_BLUR)
        near = self.near_good_ones(panoramas.places)
        least_broken = torch.where(blur <= self.most_blur, broken, 1)[near].amin(1)
        if self.sharpest > MOST_BLUR or len(near) == 0:
            raise CameraPickerError("No place in this splat shows a clean picture.")
        self.most_broken = max(MOST_BROKEN, best_of(least_broken))
        return self.usable(panoramas[near], turns[near], blur[near], broken[near])

    def visit(
        self, places: torch.Tensor, turns: torch.Tensor, least_shown: float
    ) -> Candidates:
        near = self.near_good_ones(places)
        panoramas = look_around(self.splats, places[near], self.rays)
        self.visited += len(panoramas)
        blur, broken = self.faults(panoramas, turns[near], least_shown)
        return self.usable(panoramas, turns[near], blur, broken)

    def near_good_ones(self, places: torch.Tensor) -> torch.Tensor:
        """The rows of the places that several good places see."""
        witnesses = min(WITNESSES, len(self.good))
        return (times_seen(places, self.good) >= witnesses).nonzero()[:, 0]

    def faults(
        self, panoramas: Panoramas, turns: torch.Tensor, least_shown: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rays = self.rays.thinned()
        return picture_faults(panoramas.thinned(), rays, turns, self.frame, least_shown)

    def usable(
        self,
        panoramas: Panoramas,
        turns: torch.Tensor,
        blur: torch.Tensor,
        broken: torch.Tensor,
    ) -> Candidates:
        good = (blur <= self.most_blur) & (broken <= self.most_broken)
        usable = torch.zeros((len(turns), LOOKS), dtype=torch.bool, device="cuda")
        usable[:, : good.shape[1]] = good
        candidates = Candidates(panoramas, turns.expand(-1, LOOKS, -1, -1), usable)
        return candidates[usable.any(1).nonzero()[:, 0]]


def usual_distance(candidates: Candidates, rays: Rays, up: torch.Tensor) -> float:
    """How far away most of what lies below the horizon is."""
    panoramas, rays = candidates.panoramas.thinned(), rays.thinned()
    seen = clear_rays(panoramas) & (rays.below(up) > 0)
    if not seen.any():
        seen = whole_rays(panoramas)
    return panoramas.distance[seen].median().item()


def surface_around(
    places: torch.Tensor,
    splats: SplatTensors,
    distance: float,
    target: Target | None,
    worth: torch.Tensor | None,
) -> Surface:
    reach = SURROUNDINGS * distance
    cell = distance / CELLS_PER_DISTANCE
    if target is not None:
        cell = min(cell, target.radius / CELLS_PER_TARGET)
    low, high = places.amin(0) - reach, places.amax(0) + reach
    return surface_of(splats, grid_of(low, high, cell, MOST_SURFACE_CELLS), worth)


def warnings_about(
    left_out: int, up: Up, target: Target | None, scout: Scout, usable: int
) -> Iterator[str]:
    if left_out:
        yield (
            f"{left_out} splats are invisible or hold broken numbers. "
            "They were left out."
        )
    if up.certainty < SURE:
        yield (
            "The up direction is a guess: "
            f"only {up.certainty:.0%} of the evidence speaks for it."
        )
    if target is None and scout.least_missing > MUCH_MISSING:
        yield (
            "Even from the best places "
            f"{scout.least_missing:.0%} of what lies below the horizon is broken or "
            "missing. If this is a single object without surroundings, pass all its "
            "splats as `region`."
        )
    if scout.sharpest > BLURRY:
        yield "This splat is blurred: even its sharpest pictures show large smears."
    if scout.most_broken > MOST_BROKEN:
        yield (
            "Nearly every place in this splat shows broken pictures. "
            f"Up to {scout.most_broken:.0%} of a picture may be broken."
        )
    if usable < FEW_PLACES:
        yield (
            f"Only {usable} of {scout.visited} places show a clean picture, "
            "so there was little to choose from."
        )


def explore(
    splat: Splat,
    frame: Frame,
    region: Box | np.ndarray | None,
    weights: np.ndarray | None,
    generator: torch.Generator,
) -> Explored:
    everything, rays = to_tensors(splat), panorama_rays()
    rows = (everything.opacities > INVISIBLE).nonzero()[:, 0]
    splats = everything.pick(rows)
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
    if len(places) == 0:
        raise CameraPickerError(
            "This splat has no solid surface with free space in front of it."
            if target is None
            else "There is no free place from which the whole region can be seen."
        )
    panoramas = look_around(splats, places, rays)
    up = find_up(splats, panoramas, rays)

    def turns_at(places: torch.Tensor) -> torch.Tensor:
        if target is None:
            return looks_around(len(places), up.direction, generator)
        return looks_at(places, target.centre.expand_as(places), up.direction)

    least_shown = LEAST_SHOWN if target is None else 0
    scout = Scout(splats, frame, rays, up.direction)
    candidates = scout.start(panoramas, turns_at(places), least_shown)
    del panoramas
    for _ in range(MORE_ROUNDS):
        good = candidates.panoramas.places
        near = places_near(space, good, STEP * usual.item(), MORE_PLACES, generator)
        more = scout.visit(near, turns_at(near), least_shown)
        candidates = joined([candidates, more])
    distance = usual_distance(candidates, rays, up.direction)
    places = candidates.panoramas.places
    surface = surface_around(places, splats, distance, target, worth)
    if target is None:
        on_rings, aims = rings(space, surface, up.direction, frame.half_view)
        known = torch.cdist(on_rings, places).amin(1) < usual
        on_rings, aims = on_rings[known], aims[known]
        if len(on_rings):
            turns = looks_at(on_rings, aims, up.direction)
            circles = scout.visit(on_rings, turns, 0)
            candidates = joined([candidates, circles])
    warnings = warnings_about(
        len(splat) - len(rows), up, target, scout, len(candidates)
    )
    return Explored(
        splats, frame, rays, up, space, candidates, surface, tuple(warnings)
    )
