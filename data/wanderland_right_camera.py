"""Corrects the photos of the right camera of Wanderland and measures how they fit.

The source flattened the fisheye photos of both cameras with the lens of the left
one. The right photos are therefore turned by 1 to 9 degrees against their cameras.
"""

import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation
from scipy.stats import trim_mean

from shared.cameras import Camera

# Lanczos looks 4 pixels far.
REACH = 4

DRAWN_SIDE = 400
POINT_SIZE = 0.05
PATCH = 24
SEARCH = 32
FEWEST_PATCHES = 100
FEWEST_PHOTOS = 6


@dataclass(frozen=True)
class Fisheye:
    matrix: NDArray[np.float64]
    distortion: NDArray[np.float64]

    def bend(self, rays: NDArray[np.float64]) -> NDArray[np.float64]:
        """`rays` are x and y at a distance of 1."""
        pixels = cv2.fisheye.distortPoints(rays[:, None], self.matrix, self.distortion)
        return pixels[:, 0].astype(np.float64)

    def straighten(self, pixels: NDArray[np.float64]) -> NDArray[np.float64]:
        rays = cv2.fisheye.undistortPoints(
            pixels[:, None], self.matrix, self.distortion
        )
        return rays[:, 0].astype(np.float64)


def read_fisheyes(transforms: bytes) -> dict[str, Fisheye]:
    """Returns the lens of each side from transforms.json."""
    names = ("fl_x", "fl_y", "cx", "cy", "k1", "k2", "k3", "k4")
    lenses: dict[str, set[tuple[float, ...]]] = {"left": set(), "right": set()}
    for frame in json.loads(transforms)["frames"]:
        side = frame["file_path"].replace("\\", "/").split("/")[0]
        lenses[side].add(tuple(frame[name] for name in names))
    fisheyes = {}
    for side, found in lenses.items():
        if len(found) != 1:
            raise ValueError(f"transforms.json has {len(found)} lenses for {side}")
        fx, fy, cx, cy, *distortion = next(iter(found))
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        fisheyes[side] = Fisheye(matrix, np.array(distortion, np.float64))
    return fisheyes


def add_depth(rays: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.column_stack([rays, np.ones(len(rays))])


def get_directions(rays: NDArray[np.float64]) -> NDArray[np.float64]:
    directions = add_depth(rays)
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def find_shared_lens(cameras: Iterable[Camera]) -> Camera:
    """Returns one of the cameras, after a check that all have the same lens."""
    lenses = {
        (camera.width, camera.height, camera.focal, camera.centre): camera
        for camera in cameras
    }
    if len(lenses) != 1:
        raise ValueError(f"the photos have {len(lenses)} lenses instead of one")
    return next(iter(lenses.values()))


@dataclass(frozen=True)
class Correction:
    """Where each new pixel is in the photo of the source, and the new camera."""

    columns: NDArray[np.float32]
    rows: NDArray[np.float32]
    focal: tuple[float, float]
    turn: NDArray[np.float64]

    @classmethod
    def between(cls, flat: Camera, left: Fisheye, right: Fisheye) -> "Correction":
        rows, columns = np.indices((flat.height, flat.width))
        centres = np.column_stack([columns.ravel(), rows.ravel()]) + 0.5
        middle = np.array(flat.centre)

        stored = (centres - middle) / flat.focal
        true = right.straighten(left.bend(stored))
        # This turn keeps the new photo as close as possible to the stored one.
        turn = Rotation.align_vectors(get_directions(true), get_directions(stored))[0]
        turn = turn.as_matrix()

        # A slightly narrower view leaves no pixel without a source.
        for zoom in np.arange(1, 1.2, 0.0025):
            focal = np.array(flat.focal) * zoom
            rays = add_depth((centres - middle) / focal) @ turn.T
            found = left.straighten(right.bend(rays[:, :2] / rays[:, 2:]))
            source = found * flat.focal + middle - 0.5
            last = np.array([flat.width, flat.height]) - 1 - REACH
            if np.all((source >= REACH) & (source <= last)):
                shape = flat.height, flat.width
                return cls(
                    source[:, 0].reshape(shape).astype(np.float32),
                    source[:, 1].reshape(shape).astype(np.float32),
                    (float(focal[0]), float(focal[1])),
                    turn,
                )
        raise ValueError("the lenses are too different to correct the right photos")

    def correct_camera(self, camera: Camera) -> Camera:
        turn = np.eye(4)
        turn[:3, :3] = self.turn.T
        return replace(
            camera, focal=self.focal, world_to_camera=turn @ camera.world_to_camera
        )

    def correct_photo(self, photo: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return cv2.remap(photo, self.columns, self.rows, cv2.INTER_LANCZOS4).astype(
            np.uint8
        )

    def correct_mask(self, mask: NDArray[np.bool]) -> NDArray[np.bool]:
        """Also hides the pixels that took a part of their colour from a hidden one."""
        reach = np.ones((2 * REACH + 1, 2 * REACH + 1), np.uint8)
        safe = cv2.erode(mask.astype(np.uint8), reach)
        return cv2.remap(safe, self.columns, self.rows, cv2.INTER_NEAREST) > 0


def draw_points(
    positions: NDArray[np.float32], shades: NDArray[np.float32], camera: Camera
) -> tuple[NDArray[np.float32], NDArray[np.bool]]:
    """Returns the drawn points in grey and where something was drawn."""
    pose = camera.world_to_camera.astype(np.float32)
    seen = positions @ pose[:3, :3].T + pose[:3, 3]
    in_front = seen[:, 2] > 0.3
    seen, shades = seen[in_front], shades[in_front]
    depth = seen[:, 2]
    scale = DRAWN_SIDE / camera.width
    columns = (seen[:, 0] / depth * camera.focal[0] + camera.centre[0]) * scale
    rows = (seen[:, 1] / depth * camera.focal[1] + camera.centre[1]) * scale
    inside = (np.minimum(columns, rows) >= 0) & (np.maximum(columns, rows) < DRAWN_SIDE)
    columns, rows = columns[inside].astype(int), rows[inside].astype(int)
    depth, shades = depth[inside], shades[inside]
    radii = (POINT_SIZE / depth * camera.focal[0] * scale / 2).astype(int).clip(0, 4)

    squares = []
    for radius in range(5):
        chosen = np.flatnonzero(radii == radius)
        reach = range(-radius, radius + 1)
        squares += [
            (rows[chosen] + down, columns[chosen] + right, chosen)
            for down in reach
            for right in reach
        ]
    rows, columns, chosen = (
        np.concatenate(part) for part in zip(*squares, strict=True)
    )
    inside = (np.minimum(columns, rows) >= 0) & (np.maximum(columns, rows) < DRAWN_SIDE)
    rows, columns, chosen = rows[inside], columns[inside], chosen[inside]
    far_to_near = np.argsort(-depth[chosen])
    rows, columns, chosen = (part[far_to_near] for part in (rows, columns, chosen))
    drawing = np.zeros((DRAWN_SIDE, DRAWN_SIDE), np.float32)
    drawing[rows, columns] = shades[chosen]
    is_drawn = np.zeros(drawing.shape, bool)
    is_drawn[rows, columns] = True
    return drawing, is_drawn


def find_shifts(
    photo: NDArray[np.uint8],
    camera: Camera,
    positions: NDArray[np.float32],
    shades: NDArray[np.float32],
) -> NDArray[np.float64]:
    """Finds patches of the drawn points in the photo.

    Returns x, y and the shift to the right and down of each patch, all in pixels of
    a photo that is DRAWN_SIDE wide.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    size = (DRAWN_SIDE, DRAWN_SIDE)
    grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    grey = cv2.GaussianBlur(grey, (0, 0), 1)
    drawing, is_drawn = draw_points(positions, shades, camera)
    drawing = cv2.GaussianBlur(drawing, (0, 0), 1)

    shifts = []
    middles = range(PATCH, DRAWN_SIDE - PATCH + 1, 16)
    for y in middles:
        for x in middles:
            window = np.s_[y - PATCH : y + PATCH, x - PATCH : x + PATCH]
            if is_drawn[window].mean() < 0.95 or drawing[window].std() < 8:
                continue
            top, left = max(0, y - PATCH - SEARCH), max(0, x - PATCH - SEARCH)
            area = grey[top : y + PATCH + SEARCH, left : x + PATCH + SEARCH]
            alike = cv2.matchTemplate(area, drawing[window], cv2.TM_CCOEFF_NORMED)
            _, best, _, (column, row) = cv2.minMaxLoc(alike)
            if best > 0.6:
                shifts.append((x, y, left + column + PATCH - x, top + row + PATCH - y))
    return np.array(shifts, np.float64).reshape(-1, 4)


def measure_misfit(shifts: Collection[NDArray[np.float64]]) -> dict[str, float | None]:
    """Says how far the drawn points are from the photos. Takes one array per photo.

    `middle` and `border` are the shift that all patches in this part of the photos
    share. Three of four photos are shifted by less than `photo`, which also finds
    photos that are wrong in different directions. The values are in pixels of a
    photo that is 800 wide, as in the source. What rests on too little has no value.

    One patch can be found in a wrong place, so the middle half of them counts.
    """
    scale = 800 / DRAWN_SIDE
    found = np.concatenate([np.empty((0, 4)), *shifts])
    from_middle = np.abs(found[:, :2] - DRAWN_SIDE / 2).max(axis=1)
    parts = {"middle": from_middle < 90, "border": from_middle >= 130}
    misfit: dict[str, float | None] = {
        part: float(np.linalg.norm(trim_mean(found[chosen, 2:], 0.25))) * scale
        if chosen.sum() >= FEWEST_PATCHES
        else None
        for part, chosen in parts.items()
    }
    by_photo = [
        np.linalg.norm(np.median(photo[:, 2:], axis=0))
        for photo in shifts
        if len(photo) > 10
    ]
    misfit["photo"] = (
        float(np.quantile(by_photo, 0.75)) * scale
        if len(by_photo) >= FEWEST_PHOTOS
        else None
    )
    return misfit
