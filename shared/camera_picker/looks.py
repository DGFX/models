"""The pictures a camera could take from one place."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from shared.cameras import Camera


@dataclass(frozen=True)
class Frame:
    """The size of a picture and the lens that takes it."""

    width: int
    height: int
    focal: tuple[float, float]
    centre: tuple[float, float]

    @property
    def half_view(self) -> float:
        """Half of the smaller field of view, in radians."""
        across, down = self.width / self.focal[0], self.height / self.focal[1]
        return math.atan(min(across, down) / 2)


def frame_of(size: tuple[int, int], field_of_view: float) -> Frame:
    width, height = size
    focal = width / 2 / math.tan(math.radians(field_of_view) / 2)
    return Frame(width, height, (focal, focal), (width / 2, height / 2))


def frame_of_camera(camera: Camera) -> Frame:
    return Frame(camera.width, camera.height, camera.focal, camera.centre)


def camera_at(
    frame: Frame, place: torch.Tensor, turn: torch.Tensor, name: str = ""
) -> Camera:
    left, _, right = np.linalg.svd(turn.cpu().double().numpy())
    pose = np.eye(4)
    pose[:3, :3] = left @ right
    pose[:3, 3] = -pose[:3, :3] @ place.cpu().double().numpy()
    return Camera(name, frame.width, frame.height, frame.focal, frame.centre, pose)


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
