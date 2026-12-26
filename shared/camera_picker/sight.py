"""What each look of each place shows, and whether that is worth recording."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from shared.camera_picker.coverage import (
    LOOKS,
    Sightings,
    sphere_directions,
)
from shared.camera_picker.looks import Frame, turns_towards, upright_directions
from shared.camera_picker.panorama import Panoramas, Rays, rays_to
from shared.camera_picker.space import Surface

YAWS = 16
PITCHES = (-40, -15, 10, 35)
EMPTY_BELOW = 0.1
HALF_OPEN = 0.5
SOLID_FROM = 0.9
WRONG_COLOUR = 0.2
BLURRED = 0.4
BLURRED_AROUND = 0.2
SMEARED = 0.2
FILLS_THE_PICTURE = 2.0
SHARPEST = 0.005
LEAST_SHOWN = 0.3
RAYS_TO_SEE = 3


@dataclass(frozen=True)
class Candidates:
    """Places, 64 looks from each of them, and which of these are worth taking."""

    panoramas: Panoramas
    turns: torch.Tensor
    usable: torch.Tensor

    def __len__(self) -> int:
        return len(self.panoramas)

    def __getitem__(self, rows: torch.Tensor) -> "Candidates":
        return Candidates(self.panoramas[rows], self.turns[rows], self.usable[rows])


def joined(parts: Sequence[Candidates]) -> Candidates:
    return Candidates(
        Panoramas.joined([part.panoramas for part in parts]),
        torch.cat([part.turns for part in parts]),
        torch.cat([part.usable for part in parts]),
    )


def whole_rays(panoramas: Panoramas) -> torch.Tensor:
    """Where something solid is seen, in a colour that can be."""
    solid = panoramas.opacity >= SOLID_FROM
    return solid & (panoramas.wrong_colour <= WRONG_COLOUR)


def clear_rays(panoramas: Panoramas, blurred: float = BLURRED) -> torch.Tensor:
    return whole_rays(panoramas) & (panoramas.blur <= blurred)


def missing_shares(panoramas: Panoramas, sizes: torch.Tensor) -> torch.Tensor:
    """How much of what lies around each place is broken or not there at all.

    `sizes` holds the solid angle of each ray that counts and 0 for all others.
    """
    missing = ~clear_rays(panoramas, BLURRED_AROUND)
    return missing.float() @ sizes / sizes.sum(0)


def times_seen(places: torch.Tensor, panoramas: Panoramas) -> torch.Tensor:
    """From how many of the panoramas nothing stands in the way to each place."""
    times = torch.zeros(len(places), dtype=torch.long, device="cuda")
    for place, distance, opacity in zip(
        panoramas.places, panoramas.distance, panoramas.opacity, strict=True
    ):
        towards = places - place
        rays = rays_to(towards)
        nearer = towards.norm(dim=1) < distance[rays]
        times += nearer | (opacity[rays] < HALF_OPEN)
    return times


def looks_around(
    count: int, up: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """The same 64 looks for every place, each place turned by a random angle."""
    starts = torch.rand((count, 1), generator=generator).cuda() * 2 * math.pi
    yaws = torch.arange(YAWS, device="cuda").repeat(len(PITCHES)) * 2 * math.pi / YAWS
    pitches = torch.tensor(PITCHES, device="cuda").repeat_interleave(YAWS).deg2rad()
    towards = upright_directions(up, starts + yaws, pitches.expand(count, -1))
    return turns_towards(towards, up)


def looks_at(
    places: torch.Tensor, aims: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    towards = torch.nn.functional.normalize(aims - places, dim=1)
    return turns_towards(towards, up)[:, None]


def picture_shares(rays: Rays, turns: torch.Tensor, frame: Frame) -> torch.Tensor:
    """The share of the picture that each ray of a panorama fills."""
    towards = torch.einsum("...ij,rj->...ri", turns, rays.towards)
    ahead = towards[..., 2].clamp(min=1e-6)
    across = towards[..., 0] / ahead * frame.focal[0] + frame.centre[0]
    down = towards[..., 1] / ahead * frame.focal[1] + frame.centre[1]
    inside = (towards[..., 2] > 0) & (across >= 0) & (across < frame.width)
    inside = inside & (down >= 0) & (down < frame.height)
    pixels = rays.solid_angle / ahead**3 * frame.focal[0] * frame.focal[1]
    return torch.where(inside, pixels / (frame.width * frame.height), 0)


def picture_means(
    rays: Rays, turns: torch.Tensor, frame: Frame, values: torch.Tensor
) -> torch.Tensor:
    """The mean of each value of the rays over the picture of every look."""
    means = values.new_zeros((*turns.shape[:2], values.shape[-1]))
    for looks, rows, mean in zip(turns, values, means, strict=True):
        shares = picture_shares(rays, looks, frame)
        mean[:] = shares @ rows / shares.sum(1, keepdim=True)
    return means


def picture_faults(
    panoramas: Panoramas,
    rays: Rays,
    turns: torch.Tensor,
    frame: Frame,
    least_shown: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """How blurred the picture of every look is, and how much of it is broken.

    The blur is the size of the splats as an angle, as the geometric mean over the
    picture. A broken part counts as one splat that fills the picture. An empty part,
    such as the sky, does not count, but `least_shown` of the picture has to be whole.
    """
    whole, empty = whole_rays(panoramas), panoramas.opacity <= EMPTY_BELOW
    size = torch.where(whole, panoramas.longest, FILLS_THE_PICTURE)
    size = size.clamp(SHARPEST, FILLS_THE_PICTURE).log()
    values = torch.stack([size * ~empty, ~empty, whole], -1).float()
    size, filled, whole = picture_means(rays, turns, frame, values).unbind(-1)
    blur = (size / filled.clamp(min=1e-6)).exp()
    return torch.where(whole > least_shown, blur, FILLS_THE_PICTURE), filled - whole


def seen_from(
    candidates: Candidates,
    number: int,
    rays: Rays,
    frame: Frame,
    surface: Surface,
) -> Sightings:
    """The surface cells that the usable looks of one place show clearly.

    A cell under a splat that looks large from here does not count: nobody can tell
    whether anything but a smear is there.
    """
    panorama = candidates.panoramas[number : number + 1]
    points = panorama.places + rays.towards * panorama.distance[0, :, None]
    sharp = whole_rays(panorama)[0] & (panorama.longest[0] <= SMEARED)
    hits = torch.where(sharp, surface.cells_at(points), -1)
    kept = (hits >= 0).nonzero()[:, 0]
    cells, inverse = hits[kept].unique(return_inverse=True)
    inside = picture_shares(rays, candidates.turns[number], frame)[:, kept].T > 0
    counts = torch.zeros((len(cells), LOOKS), dtype=torch.int32, device="cuda")
    counts.index_add_(0, inverse, (inside & candidates.usable[number]).int())
    bits = torch.arange(LOOKS, device="cuda")
    looks = ((counts >= RAYS_TO_SEE).long() << bits).sum(1)
    cells, looks = cells[looks != 0], looks[looks != 0]
    towards = surface.grid.centres_of(cells) - panorama.places
    direction = (towards @ sphere_directions().T).argmax(1)
    return Sightings(torch.full_like(cells, number), cells, direction, looks)
