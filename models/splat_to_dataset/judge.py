"""Measures sets of cameras against the same surface, whoever placed them."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from shared.camera_picker.coverage import DIRECTIONS
from shared.camera_picker.explore import Explored, surface_around, usual_distance
from shared.camera_picker.looks import Frame, frame_of_camera
from shared.camera_picker.picker import standing
from shared.camera_picker.sight import (
    Candidates,
    bad_and_clear,
    joined,
    picture_shares,
    seen_from,
)
from shared.cameras import Camera
from shared.renderer import SplatTensors, render

SOLID_FROM = 0.5
LEAST_SOLID = 0.1
NEAR_CELLS = 2
MUCH_NEAR = 0.25
SMALL_PIXELS = 160
SAME_DEPTH = 0.1
SAME_SIDE = math.cos(math.radians(60))
MUCH_FARTHER = 3
PHOTOS_THAT_AGREE = 2


@dataclass(frozen=True)
class Measured:
    """How good a set of cameras is.

    `pairs` is the share of all pairs of surface cell and direction that can be seen
    from any clean place or by any real camera. `real_pairs` counts only those that
    the real cameras see, all of them together. `known` is the share of each picture
    that real photos show too.
    """

    pairs: float
    real_pairs: float
    surface: float
    inside: tuple[bool, ...]
    nothing: tuple[bool, ...]
    broken: tuple[float, ...]
    known: tuple[float, ...]


@dataclass(frozen=True)
class SmallView:
    """A small picture of the depth that a camera sees, and where its pixels lie."""

    camera: Camera
    depth: torch.Tensor
    solid: torch.Tensor
    eye: torch.Tensor
    points: torch.Tensor

    @staticmethod
    def of(splats: SplatTensors, camera: Camera) -> "SmallView":
        shrink = SMALL_PIXELS / max(camera.width, camera.height)
        small = camera.resized(
            round(camera.width * shrink), round(camera.height * shrink)
        )
        view = render(splats, small)
        rows, columns = torch.meshgrid(
            torch.arange(small.height, device="cuda") + 0.5,
            torch.arange(small.width, device="cuda") + 0.5,
            indexing="ij",
        )
        ahead = torch.stack(
            [
                (columns - small.centre[0]) / small.focal[0],
                (rows - small.centre[1]) / small.focal[1],
                torch.ones_like(rows),
            ],
            -1,
        )
        eye = view.depth.new_tensor(small.position)
        turn = view.depth.new_tensor(small.world_to_camera[:3, :3])
        points = eye + (ahead * view.depth[..., None]) @ turn
        return SmallView(small, view.depth, view.alpha > SOLID_FROM, eye, points)

    def shows(self, other: "SmallView") -> torch.Tensor:
        """Which points of the other picture this one shows from a similar side."""
        pose = self.depth.new_tensor(self.camera.world_to_camera)
        x, y, depth = (other.points @ pose[:3, :3].T + pose[:3, 3]).unbind(-1)
        ahead = depth.clamp(min=1e-6)
        column = x / ahead * self.camera.focal[0] + self.camera.centre[0]
        row = y / ahead * self.camera.focal[1] + self.camera.centre[1]
        inside = (depth > 0) & (column >= 0) & (column < self.camera.width)
        inside = inside & (row >= 0) & (row < self.camera.height)
        column = column.clamp(0, self.camera.width - 1).long()
        row = row.clamp(0, self.camera.height - 1).long()
        there = self.depth[row, column]
        same = self.solid[row, column] & ((there - depth).abs() < SAME_DEPTH * there)
        mine, others = other.points - self.eye, other.points - other.eye
        sides = torch.nn.functional.cosine_similarity(mine, others, dim=-1)
        near = mine.norm(dim=-1) < MUCH_FARTHER * others.norm(dim=-1)
        return inside & same & (sides > SAME_SIDE) & near


class Judge:
    def __init__(self, found: Explored, real: Sequence[Camera]) -> None:
        self.found = found
        there = standing(real, found.splats, found.rays)
        clean = found.candidates
        distance = usual_distance(clean, found.rays, found.up.direction)
        self.surface = surface_around(
            joined([clean, there]), found.splats, distance, None, None
        )
        frames = [found.frame] * len(clean)
        self.by_real = self.pairs(there, [frame_of_camera(camera) for camera in real])
        self.every = torch.cat([self.pairs(clean, frames), self.by_real]).unique()
        self.photos = [SmallView.of(found.splats, camera) for camera in real]

    def pairs(self, places: Candidates, frames: Sequence[Frame]) -> torch.Tensor:
        keys = [torch.zeros(0, dtype=torch.long, device="cuda")]
        for number, frame in enumerate(frames):
            seen = seen_from(places, number, self.found.rays, frame, self.surface)
            keys.append(seen.cell * DIRECTIONS + seen.direction)
        return torch.cat(keys).unique()

    def known_to_photos(self, camera: Camera) -> float:
        view = SmallView.of(self.found.splats, camera)
        times = torch.zeros_like(view.depth, dtype=torch.long)
        for photo in self.photos:
            if not torch.equal(photo.eye, view.eye):
                times += photo.shows(view)
        return (view.solid & (times >= PHOTOS_THAT_AGREE)).float().mean().item()

    def measure(self, cameras: Sequence[Camera]) -> Measured:
        rays = self.found.rays
        there = standing(cameras, self.found.splats, rays)
        frames = [frame_of_camera(camera) for camera in cameras]
        seen = self.pairs(there, frames)
        cells = self.every // DIRECTIONS
        near = NEAR_CELLS * self.found.space.grid.cell
        inside, nothing, broken = [], [], []
        for number, frame in enumerate(frames):
            view = there.panoramas[number : number + 1]
            turns = there.turns[number : number + 1, :1]
            shares = picture_shares(rays, turns[0], frame)[0]
            solid = view.opacity[0] > SOLID_FROM
            crowded = float(shares @ (solid & (view.distance[0] < near)).float())
            blocked = not bool(self.found.space.is_free(view.places)[0])
            inside.append(blocked or crowded > MUCH_NEAR)
            nothing.append(float(shares @ solid.float()) < LEAST_SOLID)
            broken.append(float(bad_and_clear(view, rays, turns, frame)[0]))
        return Measured(
            pairs=torch.isin(self.every, seen).float().mean().item(),
            real_pairs=torch.isin(self.by_real, seen).float().mean().item(),
            surface=torch.isin(cells.unique(), seen // DIRECTIONS)
            .float()
            .mean()
            .item(),
            inside=tuple(inside),
            nothing=tuple(nothing),
            broken=tuple(broken),
            known=tuple(self.known_to_photos(camera) for camera in cameras),
        )
