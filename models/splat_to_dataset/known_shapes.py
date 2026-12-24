"""Splats whose depth is known exactly, because every one of them is placed here."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from shared.splats import Splat, build_splat

SPACING = 0.01
THICKNESS = 1e-4
FIRST_HARMONIC = 0.28209479177387814


class Shape(Protocol):
    colour: tuple[float, float, float]
    covers: float

    def discs(self) -> tuple[np.ndarray, np.ndarray]: ...

    def depth(self, rays: np.ndarray, grown: float) -> np.ndarray: ...

    def normals(self, points: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Sheet:
    """A flat rectangle. `across` and `down` reach from its middle to its sides."""

    middle: tuple[float, float, float]
    across: tuple[float, float, float]
    down: tuple[float, float, float]
    colour: tuple[float, float, float]
    covers: float = 1.0
    spacing: float = SPACING

    def discs(self) -> tuple[np.ndarray, np.ndarray]:
        steps = []
        for side in (np.asarray(self.across), np.asarray(self.down)):
            count = round(2 * np.linalg.norm(side) / self.spacing)
            steps.append(((np.arange(count) + 0.5) / count * 2 - 1)[:, None] * side)
        points = self.middle + steps[0][:, None] + steps[1][None]
        points = points.reshape(-1, 3)
        return points, self.normals(points)

    def depth(self, rays: np.ndarray, grown: float) -> np.ndarray:
        normal = np.cross(self.across, self.down)
        facing = rays @ normal
        facing = np.where(np.abs(facing) < 1e-9, 1e-9, facing)
        depth = np.dot(self.middle, normal) / facing
        hits = rays * depth[..., None] - self.middle
        inside = depth > 0
        for side in (np.asarray(self.across), np.asarray(self.down)):
            length = np.linalg.norm(side)
            inside &= np.abs(hits @ side) / length < length + grown
        return np.where(inside, depth, np.inf)

    def normals(self, points: np.ndarray) -> np.ndarray:
        normal = np.cross(self.across, self.down)
        return np.broadcast_to(normal / np.linalg.norm(normal), points.shape)


@dataclass(frozen=True)
class Ball:
    middle: tuple[float, float, float]
    radius: float
    colour: tuple[float, float, float]
    covers: float = 1.0
    spacing: float = SPACING

    def discs(self) -> tuple[np.ndarray, np.ndarray]:
        count = round(4 * math.pi * self.radius**2 / self.spacing**2)
        steps = np.arange(count)
        heights = 1 - 2 * (steps + 0.5) / count
        angles = steps * math.pi * (3 - math.sqrt(5))
        around = np.sqrt(1 - heights**2)
        normals = np.stack(
            [around * np.cos(angles), around * np.sin(angles), heights], 1
        )
        return self.middle + self.radius * normals, normals

    def depth(self, rays: np.ndarray, grown: float) -> np.ndarray:
        """`grown` moves the outline, the visible side stays where it is."""
        length = (rays**2).sum(-1)
        along = rays @ np.asarray(self.middle)
        apart = np.dot(self.middle, self.middle) - along**2 / length
        rest = np.maximum(self.radius**2 - apart, 0)
        depth = along / length - np.sqrt(rest / length)
        return np.where(np.sqrt(apart) < self.radius + grown, depth, np.inf)

    def normals(self, points: np.ndarray) -> np.ndarray:
        return (points - self.middle) / self.radius


def turns_to(normals: np.ndarray) -> np.ndarray:
    """Quaternions that turn the z axis into the normals."""
    x, y, z = normals.T
    turns = np.stack([1 + z, -y, x, np.zeros_like(z)], 1)
    turns[z < -1 + 1e-9] = (0, 1, 0, 0)
    return turns / np.linalg.norm(turns, axis=1, keepdims=True)


def splat_of(shapes: Sequence[Shape]) -> Splat:
    """Where the discs overlap, they stop `covers` of the light."""
    positions, sizes, turns, opacities, colours = [], [], [], [], []
    for shape in shapes:
        points, normals = shape.discs()
        stops = min(-math.log(max(1 - shape.covers, 1e-9)) / (2 * math.pi), 0.99)
        positions.append(points)
        sizes.append(
            np.tile([shape.spacing, shape.spacing, THICKNESS], (len(points), 1))
        )
        turns.append(turns_to(normals))
        opacities.append(np.full(len(points), stops))
        colours.append(np.tile(shape.colour, (len(points), 1)))
    opacity = np.concatenate(opacities)
    base = (np.concatenate(colours) - 0.5) / FIRST_HARMONIC
    return build_splat(
        np.concatenate(positions),
        np.log(np.concatenate(sizes)),
        np.concatenate(turns),
        np.log(opacity / (1 - opacity)),
        base[:, None],
    )


def depths_of(
    shapes: Sequence[Shape], rays: np.ndarray, grown: float = 0
) -> np.ndarray:
    """The depth of every shape along each ray, infinite where the ray misses it."""
    return np.stack([shape.depth(rays, grown) for shape in shapes], -1)


def shape_at(shapes: Sequence[Shape], depths: np.ndarray, share: float) -> np.ndarray:
    """The number of the shape at which this share of the stopped light is stopped."""
    order = depths.argsort(-1)
    passes = np.array([1 - shape.covers for shape in shapes])
    passes = np.where(np.isfinite(depths), passes, 1)
    stopped = 1 - np.take_along_axis(passes, order, -1).cumprod(-1)
    before = (stopped < share * stopped[..., -1:]).sum(-1, keepdims=True)
    return np.take_along_axis(order, before.clip(max=len(shapes) - 1), -1)
