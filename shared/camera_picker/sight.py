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
from shared.camera_picker.panorama import Panoramas, Rays
from shared.camera_picker.space import Surface

YAWS = 16
PITCHES = (-40, -15, 10, 35)
SEE_THROUGH = (0.1, 0.9)
WRONG_COLOUR = 0.2
BLURRED = 0.12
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


def bad_rays(panoramas: Panoramas) -> torch.Tensor:
    """Where nothing solid, a colour that cannot be or a single blurred splat is seen."""
    least, most = SEE_THROUGH
    see_through = (panoramas.opacity > least) & (panoramas.opacity < most)
    wrong = panoramas.wrong_colour > WRONG_COLOUR
    return see_through | wrong | (panoramas.blur > BLURRED)


def bad_around(panoramas: Panoramas, rays: Rays) -> torch.Tensor:
    """How much of everything around each place is bad."""
    return bad_rays(panoramas).float() @ rays.solid_angle / (4 * math.pi)


def clear_rays(panoramas: Panoramas) -> torch.Tensor:
    return (panoramas.opacity >= SEE_THROUGH[1]) & ~bad_rays(panoramas)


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


def bad_shares(
    panoramas: Panoramas, rays: Rays, turns: torch.Tensor, frame: Frame
) -> torch.Tensor:
    """How much of the picture of every look is bad."""
    bad = bad_rays(panoramas).float()
    shares = [
        picture_shares(rays, looks, frame) @ row
        for looks, row in zip(turns, bad, strict=True)
    ]
    return torch.stack(shares)


def seen_from(
    candidates: Candidates,
    number: int,
    rays: Rays,
    frame: Frame,
    surface: Surface,
) -> Sightings:
    """The surface cells that the usable looks of one place show."""
    panorama = candidates.panoramas[number : number + 1]
    points = panorama.places + rays.towards * panorama.distance[0, :, None]
    hits = torch.where(clear_rays(panorama)[0], surface.cells_at(points), -1)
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
