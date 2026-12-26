"""What a place sees in every direction, as the six sides of a cube around it."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from shared.camera_picker.looks import camera_at, frame_of
from shared.camera_picker.space import sorted_axes
from shared.renderer import SplatTensors, render_features, seen_colours

PLACES_AT_ONCE = 8
MOST_SPLATS_AT_ONCE = 2**24
SIDE_PIXELS = 128
EVERY_FIFTH = 5
SIGNS = 5
SIDE_TURNS = (
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
)


@dataclass(frozen=True)
class Rays:
    """The directions of the pixels of the cube, the same for every place."""

    towards: torch.Tensor
    solid_angle: torch.Tensor

    def below(self, up: torch.Tensor) -> torch.Tensor:
        """The solid angle of the rays below the horizon, 0 for the others."""
        return self.solid_angle * (self.towards @ up < 0)

    def thinned(self) -> "Rays":
        return Rays(self.towards[::EVERY_FIFTH], self.solid_angle[::EVERY_FIFTH])


@dataclass(frozen=True)
class Panoramas:
    """One row for each place and one column for each ray.

    All signs but the opacity are the mean over what the ray meets.
    """

    places: torch.Tensor
    signs: torch.Tensor

    def __len__(self) -> int:
        return len(self.places)

    def __getitem__(self, rows: torch.Tensor) -> "Panoramas":
        return Panoramas(self.places[rows], self.signs[rows])

    def thinned(self) -> "Panoramas":
        """With every fifth ray, which is enough to judge a whole picture."""
        return Panoramas(self.places, self.signs[:, ::EVERY_FIFTH])

    @staticmethod
    def joined(parts: Sequence["Panoramas"]) -> "Panoramas":
        return Panoramas(
            torch.cat([part.places for part in parts]),
            torch.cat([part.signs for part in parts]),
        )

    @property
    def opacity(self) -> torch.Tensor:
        return self.signs[..., 0]

    @property
    def distance(self) -> torch.Tensor:
        return self.signs[..., 1]

    @property
    def wrong_colour(self) -> torch.Tensor:
        """How far the colour lies outside of what a picture can hold.

        That happens where a splat is seen from a side that no photo showed.
        """
        return self.signs[..., 2]

    @property
    def blur(self) -> torch.Tensor:
        """The size of the splats as an angle, in radians."""
        return self.signs[..., 3]

    @property
    def longest(self) -> torch.Tensor:
        """The longest axis of the splats as an angle, in radians."""
        return self.signs[..., 4]


def side_turns() -> torch.Tensor:
    return torch.tensor(SIDE_TURNS, dtype=torch.float32, device="cuda")


def panorama_rays() -> Rays:
    steps = (torch.arange(SIDE_PIXELS, device="cuda") + 0.5) / SIDE_PIXELS * 2 - 1
    down, across = torch.meshgrid(steps, steps, indexing="ij")
    in_side = torch.stack([across, down, torch.ones_like(down)], -1).reshape(-1, 3)
    stretch = in_side.norm(dim=-1)
    towards = torch.einsum("sji,pj->spi", side_turns(), in_side / stretch[:, None])
    return Rays(towards.reshape(-1, 3), ((2 / SIDE_PIXELS) ** 2 / stretch**3).repeat(6))


def rays_to(points: torch.Tensor) -> torch.Tensor:
    """The number of the ray that passes nearest to each point, seen from (0, 0, 0)."""
    in_sides = points @ side_turns().mT
    ahead, side = in_sides[..., 2].max(0)
    across, down, _ = in_sides[side, torch.arange(len(points), device="cuda")].unbind(
        -1
    )
    column, row = (
        ((step / ahead + 1) / 2 * SIDE_PIXELS).long().clamp(0, SIDE_PIXELS - 1)
        for step in (across, down)
    )
    return (side * SIDE_PIXELS + row) * SIDE_PIXELS + column


def wrong_colours(splats: SplatTensors, place: torch.Tensor) -> torch.Tensor:
    pose = torch.eye(4, device="cuda")
    pose[:3, 3] = -place
    colours = seen_colours(splats, pose)
    return (colours - colours.clamp(0, 1)).abs().sum(-1)


def look_around(splats: SplatTensors, places: torch.Tensor, rays: Rays) -> Panoramas:
    frame = frame_of((SIDE_PIXELS, SIDE_PIXELS), 90)
    axes = sorted_axes(splats)[1]
    sizes = torch.stack([axes[:, :2].prod(1).sqrt(), axes[:, 0]])
    signs = torch.zeros((len(places), len(rays.towards), SIGNS), device="cuda")
    fitting = MOST_SPLATS_AT_ONCE // len(splats.positions)
    at_once = max(1, min(PLACES_AT_ONCE, fitting))
    for first in range(0, len(places), at_once):
        some = places[first : first + at_once]
        own_signs = []
        for place in some:
            distance = (splats.positions - place).norm(dim=1).clamp(min=1e-6)
            own_signs += [distance, wrong_colours(splats, place), *sizes / distance]
        cameras = [
            camera_at(frame, place, turn) for place in some for turn in side_turns()
        ]
        drawn, opacity = render_features(splats, cameras, torch.stack(own_signs, 1))
        opacity = opacity.reshape(len(some), -1, 1)
        own = torch.arange(len(some), device="cuda")
        drawn = drawn.reshape(len(some), -1, len(some), SIGNS - 1)[own, :, own]
        signs[first : first + at_once] = torch.cat(
            [opacity, drawn / opacity.clamp(min=1e-6)], -1
        )
    return Panoramas(places, signs)
