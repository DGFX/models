"""Other ways to place the same number of cameras, to compare the picker with."""

import heapq
import math
from collections.abc import Sequence

import numpy as np
import torch
from gsplat.cuda._wrapper import fully_fused_projection
from torch.nn.functional import normalize

from shared.camera_picker.coverage import LOOKS, sphere_directions
from shared.camera_picker.explore import Explored, box_around
from shared.camera_picker.looks import (
    Frame,
    camera_at,
    frame_of,
    turns_towards,
    upright_directions,
)
from shared.camera_picker.places import random_places
from shared.camera_picker.sight import looks_around
from shared.cameras import Camera
from shared.renderer import SplatTensors, render_features

COVER_DIRECTIONS = 128
COVER_NEAR, COVER_FAR = 0.01, 1e10
COVER_SMALLEST = 3.0
COVER_BLUR = 0.3
COVER_SHRINK = 4
ROWS_AT_ONCE = 2**18
ORBIT_RADIUS = 2.0
ORBIT_VIEW = 40


def cameras_at(frame: Frame, places: torch.Tensor, turns: torch.Tensor) -> list[Camera]:
    return [
        camera_at(frame, place, turn, f"{number:04}.png")
        for number, (place, turn) in enumerate(zip(places, turns, strict=True), 1)
    ]


def random_free(
    found: Explored, count: int, generator: torch.Generator
) -> list[Camera]:
    """Free random places near a surface, each with one random look."""
    places = random_places(found.space, count, generator)
    turns = looks_around(count, found.up.direction, generator)
    looks = torch.randint(LOOKS, (count,), generator=generator).cuda()
    chosen = turns[torch.arange(count, device="cuda"), looks]
    return cameras_at(found.frame, places, chosen)


def clean_looks(
    found: Explored, count: int, generator: torch.Generator
) -> list[Camera]:
    """Random looks out of those that passed the render check."""
    usable = found.candidates.usable.nonzero()
    rows = torch.randperm(len(usable), generator=generator)[:count]
    places, looks = usable[rows.cuda()].unbind(1)
    chosen = found.candidates.turns[places, looks]
    return cameras_at(found.frame, found.candidates.panoramas.places[places], chosen)


def farthest(pool: Sequence[Camera], count: int, distance: float) -> list[Camera]:
    """Always the view that is farthest from all others in place and direction."""
    signs = np.stack(
        [
            np.append(camera.position / distance, camera.world_to_camera[2, :3])
            for camera in pool
        ]
    )
    chosen = [0]
    nearest = np.linalg.norm(signs - signs[0], axis=1)
    while len(chosen) < count:
        chosen.append(int(nearest.argmax()))
        nearest = np.minimum(nearest, np.linalg.norm(signs - signs[chosen[-1]], axis=1))
    return [pool[number] for number in chosen]


class Cover:
    """The coverage score of COVER, https://github.com/chengine/nbv_gym.

    Every splat remembers from which of 128 directions a camera had it in view, also
    when something stood in front of it. A view scores low when its picture shows
    splats whose nearest known direction is far from its own.
    """

    def __init__(self, splats: SplatTensors) -> None:
        self.splats = splats
        self.ways = sphere_directions(COVER_DIRECTIONS)
        shape = (len(splats.positions), COVER_DIRECTIONS)
        self.seen = torch.zeros(shape, dtype=torch.bool, device="cuda")

    def in_view(self, camera: Camera, smallest: float = 0) -> Sequence[torch.Tensor]:
        """The numbers of the splats in the picture, in parts."""
        pose = self.splats.positions.new_tensor(camera.world_to_camera)
        lens = self.splats.positions.new_tensor(
            [
                [camera.focal[0], 0, camera.centre[0]],
                [0, camera.focal[1], camera.centre[1]],
                [0, 0, 1],
            ]
        )
        _, _, rows, *_ = fully_fused_projection(
            self.splats.positions,
            None,
            self.splats.rotations,
            self.splats.sizes,
            pose[None],
            lens[None],
            camera.width,
            camera.height,
            eps2d=COVER_BLUR,
            packed=True,
            near_plane=COVER_NEAR,
            far_plane=COVER_FAR,
            radius_clip=smallest,
        )
        return rows.split(ROWS_AT_ONCE)

    def fits(self, camera: Camera, rows: torch.Tensor) -> torch.Tensor:
        """How near the direction to each splat is to each of the 128 directions."""
        eye = self.splats.positions.new_tensor(camera.position)
        return normalize(self.splats.positions[rows] - eye, dim=1) @ self.ways.T

    def add(self, camera: Camera) -> None:
        for rows in self.in_view(camera, COVER_SMALLEST):
            self.seen[rows, self.fits(camera, rows).argmax(1)] = True

    def score(self, camera: Camera) -> float:
        small = camera.resized(
            camera.width // COVER_SHRINK, camera.height // COVER_SHRINK
        )
        known = torch.zeros_like(self.splats.opacities)
        for rows in self.in_view(small):
            nearest = (self.fits(small, rows) + 1) / 2 * self.seen[rows]
            known[rows] = nearest.amax(1)
        drawn, opacity = render_features(self.splats, [small], known[:, None])
        solid = opacity[0] > 0
        return (drawn[0, ..., 0] * solid).sum().item() / max(int(solid.sum()), 1)


def least_covered(
    splats: SplatTensors, pool: Sequence[Camera], count: int
) -> list[Camera]:
    """Always the view with the lowest score, starting from an empty grid.

    A score can only rise. So the lowest one that is up to date wins, and all others
    need not be measured again.
    """
    cover = Cover(splats)
    chosen: list[Camera] = []
    waiting = [(0.0, number, 0) for number in range(len(pool))]
    while len(chosen) < count:
        _, number, known = heapq.heappop(waiting)
        if known == len(chosen):
            cover.add(pool[number])
            chosen.append(pool[number])
        else:
            score = cover.score(pool[number])
            heapq.heappush(waiting, (score, number, len(chosen)))
    return chosen


def halton(number: int) -> float:
    share, digit = 0.0, 0.5
    while number:
        share += digit * (number & 1)
        number, digit = number >> 1, digit / 2
    return share


def orbit(
    splats: SplatTensors, up: torch.Tensor, count: int, size: tuple[int, int]
) -> list[Camera]:
    """The orbit of `render_multiview` in https://github.com/microsoft/TRELLIS.

    It looks at the scene, scaled to a cube with sides of 1, from 2 away.
    """
    low, high = box_around(splats.positions)
    numbers = range(count)
    pitches = [math.acos(1 - 2 * number / count) - math.pi / 2 for number in numbers]
    yaws = [2 * math.pi * halton(number) for number in numbers]
    away = upright_directions(up, *torch.tensor([yaws, pitches], device="cuda"))
    places = (low + high) / 2 + ORBIT_RADIUS * (high - low).max() * away
    return cameras_at(frame_of(size, ORBIT_VIEW), places, turns_towards(-away, up))


def thinned(cameras: Sequence[Camera], count: int) -> list[Camera]:
    """The same number of real cameras, evenly spread over the whole recording."""
    steps = np.linspace(0, len(cameras) - 1, min(count, len(cameras)))
    return [cameras[number] for number in steps.round().astype(int)]
