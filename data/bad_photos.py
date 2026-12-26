"""Takes photos the way people do it wrong, for the bad splats of a place."""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor
from torch.nn.functional import conv2d, pad

from data.camera_errors import project
from shared.fitting import FitPhoto
from shared.training_scenes import ScenePhoto

GAMMA = 2.2


def stand_and_look(photos: Sequence[FitPhoto]) -> tuple[np.ndarray, np.ndarray]:
    """Returns where the cameras stand and the direction in which each one looks."""
    cameras = [photo.camera for photo in photos]
    return (
        np.stack([camera.position for camera in cameras]),
        np.stack([camera.world_to_camera[2, :3] for camera in cameras]),
    )


def near_one_another(
    photos: Sequence[FitPhoto], count: int, random: np.random.Generator
) -> list[FitPhoto]:
    """Returns one photo by chance and the ones that show nearly the same."""
    stands, looks = stand_and_look(photos)
    first = random.integers(len(photos))
    apart = np.linalg.norm(stands - stands[first], axis=1)
    turned = np.arccos((looks @ looks[first]).clip(-1, 1))
    order = np.argsort(apart / apart.max() + turned / (np.pi / 2))
    return [photos[place] for place in np.sort(order[:count])]


def middle_of_views(photos: Sequence[FitPhoto]) -> np.ndarray:
    """Returns the point that is nearest to the viewing axes of all photos."""
    stands, looks = stand_and_look(photos)
    across = np.eye(3) - looks[:, :, None] * looks[:, None, :]
    return np.linalg.solve(across.sum(0), (across @ stands[:, :, None]).sum(0))[:, 0]


def around(photos: Sequence[FitPhoto], up: Sequence[float]) -> np.ndarray:
    """Returns how many degrees each camera stands away from the first one."""
    stands, _ = stand_and_look(photos)
    arms = stands - middle_of_views(photos)
    arms -= np.outer(arms @ up, up)
    arms /= np.linalg.norm(arms, axis=1, keepdims=True)
    return np.degrees(np.arccos((arms @ arms[0]).clip(-1, 1)))


def with_wrong_camera(
    photo: FitPhoto, pixels: float, distance: float, random: np.random.Generator
) -> FitPhoto:
    """Turns and moves the camera, each by about so many pixels at this distance."""
    camera = photo.camera
    error = pixels / camera.focal[0]
    mistake = np.eye(4)
    mistake[:3, :3] = Rotation.from_rotvec(random.normal(0, error, 3)).as_matrix()
    mistake[:3, 3] = random.normal(0, error * distance, 3)
    return replace(
        photo, camera=replace(camera, world_to_camera=mistake @ camera.world_to_camera)
    )


def change_light(photo: FitPhoto, change: Callable[[Tensor], Tensor]) -> FitPhoto:
    """Changes the amount of light that fell on each pixel, not the stored numbers."""
    light = (torch.tensor(photo.picture, device="cuda") / 255) ** GAMMA
    seen = change(light).clamp(0, 1) ** (1 / GAMMA)
    return replace(photo, picture=(seen * 255).round().byte().cpu().numpy())


def with_motion_blur(
    photo: FitPhoto, length: float, random: np.random.Generator
) -> FitPhoto:
    """Smears the photo along a straight line of so many pixels."""
    radius = math.ceil(length / 2)
    angle = random.uniform(0, np.pi)
    along = np.linspace(-length / 2, length / 2, 8 * radius + 1)
    line = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
    rows = (radius + along * np.sin(angle)).round().astype(int)
    columns = (radius + along * np.cos(angle)).round().astype(int)
    np.add.at(line, (rows, columns), 1 / len(along))

    def smear(light: Tensor) -> Tensor:
        channels = light.permute(2, 0, 1)[:, None]
        wide = pad(channels, (radius,) * 4, mode="replicate")
        kernel = torch.from_numpy(line).to(light.device)[None, None]
        return conv2d(wide, kernel)[:, 0].permute(1, 2, 0)

    return change_light(photo, smear)


def with_too_little_light(photo: FitPhoto, stops: float) -> FitPhoto:
    """Halves the light so many times. The less light, the more noise."""
    electrons = 1000
    return change_light(
        photo,
        lambda light: torch.poisson(light * 2**-stops * electrons) / electrons,
    )


def with_thing(
    photo: FitPhoto, thing: ScenePhoto, spot: np.ndarray, size: float
) -> tuple[FitPhoto, np.ndarray]:
    """Shows the object of another photo as if it stood at this spot of the scene and
    had this height there. Also returns which pixels show it."""
    mask = thing.read_object_mask()
    (middle,), (depth,) = project(spot[None], photo.camera)
    if mask is None or not mask.any() or depth < size:
        return photo, np.zeros(photo.picture.shape[:2], bool)
    rows, columns = np.nonzero(mask)
    box = np.s_[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    scale = photo.camera.focal[1] * size / depth / mask[box].shape[0]
    cutout, edge = (
        cv2.resize(pixels[box], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for pixels in (thing.read_picture(), mask.astype(np.float32))
    )
    left, top = middle - np.divide(edge.shape[::-1], 2)
    shift = np.array([[1, 0, left], [0, 1, top]])
    frame = (photo.camera.width, photo.camera.height)
    cutout, edge = (cv2.warpAffine(part, shift, frame) for part in (cutout, edge))
    picture = photo.picture + edge[..., None] * (cutout.astype(float) - photo.picture)
    return replace(photo, picture=picture.round().astype(np.uint8)), edge > 0.5
