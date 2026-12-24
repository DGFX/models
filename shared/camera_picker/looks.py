"""The pictures a camera could take from one place."""

import math
from dataclasses import dataclass

import torch

from shared.camera_picker.panorama import Rays
from shared.cameras import Camera
from shared.drawing import camera_tensors


@dataclass(frozen=True)
class Frame:
    """The size of a picture and the lens that takes it."""

    width: int
    height: int
    lens: torch.Tensor

    @property
    def focal(self) -> float:
        return self.lens[0, 0].item()

    @property
    def half_view(self) -> float:
        """Half of the smaller field of view, in radians."""
        return math.atan(min(self.width, self.height) / 2 / self.focal)


def frame_of(size: tuple[int, int], field_of_view: float) -> Frame:
    width, height = size
    focal = width / 2 / math.tan(math.radians(field_of_view) / 2)
    lens = [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]
    return Frame(width, height, torch.tensor(lens, device="cuda"))


def frame_of_camera(camera: Camera) -> Frame:
    return Frame(camera.width, camera.height, camera_tensors([camera])[1][0])


def turns_towards(forward: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """World to camera turns without roll."""
    right = torch.linalg.cross(forward, up.expand_as(forward))
    right = torch.nn.functional.normalize(right, dim=-1)
    return torch.stack([right, torch.linalg.cross(forward, right), forward], -2)


def upright_directions(
    up: torch.Tensor, yaws: torch.Tensor, pitches: torch.Tensor
) -> torch.Tensor:
    helper = torch.eye(3, device=up.device)[up.abs().argmin()]
    east = torch.nn.functional.normalize(torch.linalg.cross(up, helper), dim=0)
    north = torch.linalg.cross(up, east)
    level = yaws.cos()[..., None] * east + yaws.sin()[..., None] * north
    return pitches.cos()[..., None] * level + pitches.sin()[..., None] * up


def poses_at(places: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    poses = torch.eye(4, device=places.device).repeat(*turns.shape[:-2], 1, 1)
    poses[..., :3, :3] = turns
    poses[..., :3, 3] = -(turns @ places[..., None])[..., 0]
    return poses


def picture_shares(rays: Rays, turns: torch.Tensor, frame: Frame) -> torch.Tensor:
    """The share of the picture that each ray of a panorama fills."""
    towards = torch.einsum("...ij,rj->...ri", turns, rays.towards)
    ahead = towards[..., 2].clamp(min=1e-6)
    across = towards[..., 0] / ahead * frame.lens[0, 0] + frame.lens[0, 2]
    down = towards[..., 1] / ahead * frame.lens[1, 1] + frame.lens[1, 2]
    inside = (towards[..., 2] > 0) & (across >= 0) & (across < frame.width)
    inside = inside & (down >= 0) & (down < frame.height)
    pixels = rays.solid_angle / ahead**3 * frame.lens[0, 0] * frame.lens[1, 1]
    return torch.where(inside, pixels / (frame.width * frame.height), 0)
