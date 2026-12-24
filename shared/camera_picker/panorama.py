"""What a place sees in every direction, as the six sides of a cube around it."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from shared.camera_picker.looks import camera_at, frame_of
from shared.camera_picker.space import sorted_axes
from shared.renderer import SplatTensors, render, seen_colours

SIDE_PIXELS = 128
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
    stretch: torch.Tensor
    solid_angle: torch.Tensor


@dataclass(frozen=True)
class Panoramas:
    """One row for each place and one column for each ray.

    `wrong_colour` is how far the colour lies outside of what a picture can hold.
    That happens where a splat is seen from a side that no photo showed.
    `blur` is the size of the splats as an angle.
    """

    places: torch.Tensor
    distance: torch.Tensor
    opacity: torch.Tensor
    wrong_colour: torch.Tensor
    blur: torch.Tensor

    def __len__(self) -> int:
        return len(self.places)

    def __getitem__(self, rows: torch.Tensor) -> "Panoramas":
        return Panoramas(
            self.places[rows],
            self.distance[rows],
            self.opacity[rows],
            self.wrong_colour[rows],
            self.blur[rows],
        )

    @staticmethod
    def joined(parts: Sequence["Panoramas"]) -> "Panoramas":
        return Panoramas(
            torch.cat([part.places for part in parts]),
            torch.cat([part.distance for part in parts]),
            torch.cat([part.opacity for part in parts]),
            torch.cat([part.wrong_colour for part in parts]),
            torch.cat([part.blur for part in parts]),
        )


def side_turns() -> torch.Tensor:
    return torch.tensor(SIDE_TURNS, dtype=torch.float32, device="cuda")


def panorama_rays() -> Rays:
    steps = (torch.arange(SIDE_PIXELS, device="cuda") + 0.5) / SIDE_PIXELS * 2 - 1
    down, across = torch.meshgrid(steps, steps, indexing="ij")
    in_side = torch.stack([across, down, torch.ones_like(down)], -1).reshape(-1, 3)
    stretch = in_side.norm(dim=-1)
    towards = torch.einsum("sji,pj->spi", side_turns(), in_side / stretch[:, None])
    return Rays(
        towards.reshape(-1, 3),
        stretch.repeat(6),
        ((2 / SIDE_PIXELS) ** 2 / stretch**3).repeat(6),
    )


def wrong_colours(splats: SplatTensors, place: torch.Tensor) -> torch.Tensor:
    pose = torch.eye(4, device="cuda")
    pose[:3, 3] = -place
    colours = seen_colours(splats, pose)
    return (colours - colours.clamp(0, 1)).abs().sum(-1)


def look_around(splats: SplatTensors, places: torch.Tensor, rays: Rays) -> Panoramas:
    frame = frame_of((SIDE_PIXELS, SIDE_PIXELS), 90)
    sizes = sorted_axes(splats)[1][:, :2].prod(1).sqrt()
    seen = torch.zeros((len(places), 6, SIDE_PIXELS, SIDE_PIXELS, 4), device="cuda")
    for place, sides in zip(places, seen, strict=True):
        distance = (splats.positions - place).norm(dim=1).clamp(min=1e-6)
        signs = torch.stack([wrong_colours(splats, place), sizes / distance], 1)
        for turn, side in zip(side_turns(), sides, strict=True):
            view = render(splats, camera_at(frame, place, turn), features=signs)
            side[..., 0], side[..., 1] = view.depth, view.alpha
            side[..., 2:] = view.features
    depth, opacity, wrong_colour, blur = seen.reshape(len(places), -1, 4).unbind(-1)
    return Panoramas(
        places,
        depth * rays.stretch,
        opacity,
        wrong_colour,
        blur / opacity.clamp(min=1e-6),
    )
