"""What a place sees in every direction, as the six sides of a cube around it."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from gsplat.cuda._wrapper import spherical_harmonics

from shared.camera_picker.space import sorted_axes
from shared.drawing import CardSplats, draw

FACE_PIXELS = 128
PLACES_AT_ONCE = 4
FACE_TURNS = (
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


def face_turns() -> torch.Tensor:
    return torch.tensor(FACE_TURNS, dtype=torch.float32, device="cuda")


def panorama_rays() -> Rays:
    steps = (torch.arange(FACE_PIXELS, device="cuda") + 0.5) / FACE_PIXELS * 2 - 1
    down, across = torch.meshgrid(steps, steps, indexing="ij")
    in_face = torch.stack([across, down, torch.ones_like(down)], -1).reshape(-1, 3)
    stretch = in_face.norm(dim=-1)
    towards = torch.einsum("fji,pj->fpi", face_turns(), in_face / stretch[:, None])
    return Rays(
        towards.reshape(-1, 3),
        stretch.repeat(6),
        ((2 / FACE_PIXELS) ** 2 / stretch**3).repeat(6),
    )


def face_poses(places: torch.Tensor) -> torch.Tensor:
    turns = face_turns()
    poses = torch.eye(4, device="cuda").repeat(len(places), 6, 1, 1)
    poses[..., :3, :3] = turns
    poses[..., :3, 3] = -torch.einsum("fij,pj->pfi", turns, places)
    return poses.flatten(0, 1)


def wrong_colours(splats: CardSplats, place: torch.Tensor) -> torch.Tensor:
    bands = round(splats.harmonics.shape[1] ** 0.5) - 1
    pose = torch.eye(4, device="cuda")
    pose[:3, 3] = -place
    colours = spherical_harmonics(
        bands, splats.positions, pose[None], splats.harmonics
    )[0]
    colours = colours + 0.5
    return (colours - colours.clamp(0, 1)).abs().sum(-1)


def look_around(splats: CardSplats, places: torch.Tensor, rays: Rays) -> Panoramas:
    half = FACE_PIXELS / 2
    lens = torch.tensor([[half, 0, half], [0, half, half], [0, 0, 1]], device="cuda")
    sizes = sorted_axes(splats)[1][:, :2].prod(1).sqrt()
    parts = []
    for part in places.split(PLACES_AT_ONCE):
        signs = []
        for place in part:
            distance = (splats.positions - place).norm(dim=1).clamp(min=1e-6)
            signs += [wrong_colours(splats, place), sizes / distance]
        drawing = draw(
            splats,
            face_poses(part),
            lens.expand(6 * len(part), 3, 3),
            FACE_PIXELS,
            FACE_PIXELS,
            torch.stack(signs, 1),
        )
        opacity = drawing.opacity.reshape(len(part), -1)
        drawn = drawing.colours.reshape(len(part), -1, len(part), 2)
        own = drawn[torch.arange(len(part)), :, torch.arange(len(part))]
        distance = drawing.depth.reshape(len(part), -1) * rays.stretch
        blur = own[..., 1] / opacity.clamp(min=1e-6)
        parts.append((distance, opacity, own[..., 0], blur))
    columns = [torch.cat(column) for column in zip(*parts, strict=True)]
    return Panoramas(places, *columns)
