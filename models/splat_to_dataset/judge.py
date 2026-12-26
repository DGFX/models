"""Measures sets of cameras against the same surface, whoever placed them."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from shared.camera_picker.coverage import DIRECTIONS
from shared.camera_picker.explore import Explored, surface_around, usual_distance
from shared.camera_picker.looks import Frame, frame_of_camera
from shared.camera_picker.picker import standing
from shared.camera_picker.sight import (
    Candidates,
    picture_faults,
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
class SmallViews:
    """Small pictures of the depth that cameras see, and where their pixels lie.

    All cameras need the same size.
    """

    eyes: torch.Tensor
    turns: torch.Tensor
    focal: torch.Tensor
    centre: torch.Tensor
    depth: torch.Tensor
    solid: torch.Tensor
    points: torch.Tensor

    @staticmethod
    def of(splats: SplatTensors, cameras: Sequence[Camera]) -> "SmallViews":
        shrink = SMALL_PIXELS / max(cameras[0].width, cameras[0].height)
        width, height = (
            round(side * shrink) for side in (cameras[0].width, cameras[0].height)
        )
        small = [camera.resized(width, height) for camera in cameras]
        views = [render(splats, camera) for camera in small]
        depth = torch.stack([view.depth for view in views])
        poses = np.stack([camera.world_to_camera[:3, :3] for camera in small])
        eyes = depth.new_tensor(np.stack([camera.position for camera in small]))
        turns = depth.new_tensor(poses)
        focal = depth.new_tensor([camera.focal for camera in small])
        centre = depth.new_tensor([camera.centre for camera in small])
        rows, columns = torch.meshgrid(
            torch.arange(height, device="cuda") + 0.5,
            torch.arange(width, device="cuda") + 0.5,
            indexing="ij",
        )
        places = torch.stack([columns, rows], -1).reshape(-1, 2)
        across = (places - centre[:, None]) / focal[:, None]
        ahead = torch.cat([across, torch.ones_like(across[..., :1])], -1)
        points = ahead * depth.flatten(1)[..., None] @ turns + eyes[:, None]
        solid = torch.stack([view.alpha > SOLID_FROM for view in views])
        return SmallViews(eyes, turns, focal, centre, depth, solid, points)

    def showing(
        self, eye: torch.Tensor, points: torch.Tensor, side: float = SAME_SIDE
    ) -> torch.Tensor:
        """How many of these pictures show each point from a similar side as the eye.

        `side` is the cosine of the largest angle between the two directions.
        """
        height, width = self.depth.shape[1:]
        mine, others = points - self.eyes[:, None], points - eye
        depth = (mine @ self.turns.mT)[..., 2]
        across = (mine @ self.turns.mT)[..., :2] / depth.clamp(min=1e-6)[..., None]
        places = across * self.focal[:, None] + self.centre[:, None]
        limits = places.new_tensor([width, height])
        inside = (depth > 0) & ((places >= 0) & (places < limits)).all(-1)
        column, row = places.clamp(min=0).minimum(limits - 1).long().unbind(-1)
        photo = torch.arange(len(self.eyes), device="cuda")[:, None]
        there = self.depth[photo, row, column]
        same = (there - depth).abs() < SAME_DEPTH * there
        sides = torch.nn.functional.cosine_similarity(mine, others[None], dim=-1)
        near = mine.norm(dim=-1) < MUCH_FARTHER * others.norm(dim=-1)
        another = (self.eyes != eye).any(1, keepdim=True)
        shown = self.solid[photo, row, column] & same & (sides > side) & near
        return (inside & shown & another).sum(0)


class Judge:
    def __init__(self, found: Explored, real: Sequence[Camera]) -> None:
        self.found = found
        there = standing(real, found.splats, found.rays)
        clean = found.candidates
        distance = usual_distance(clean, found.rays, found.up.direction)
        places = torch.cat([clean.panoramas.places, there.panoramas.places])
        self.surface = surface_around(places, found.splats, distance, None, None)
        frames = [found.frame] * len(clean)
        self.by_real = self.pairs(there, [frame_of_camera(camera) for camera in real])
        self.every = torch.cat([self.pairs(clean, frames), self.by_real]).unique()
        self.photos = SmallViews.of(found.splats, real)

    def pairs(self, places: Candidates, frames: Sequence[Frame]) -> torch.Tensor:
        keys = [torch.zeros(0, dtype=torch.long, device="cuda")]
        for number, frame in enumerate(frames):
            seen = seen_from(places, number, self.found.rays, frame, self.surface)
            keys.append(seen.cell * DIRECTIONS + seen.direction)
        return torch.cat(keys).unique()

    def known_to_photos(self, cameras: Sequence[Camera]) -> Iterator[float]:
        views = SmallViews.of(self.found.splats, cameras)
        for eye, points, solid in zip(
            views.eyes, views.points, views.solid.flatten(1), strict=True
        ):
            known = self.photos.showing(eye, points) >= PHOTOS_THAT_AGREE
            yield (known & solid).float().mean().item()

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
            broken.append(float(picture_faults(view, rays, turns, frame, 0)[1]))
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
            known=tuple(self.known_to_photos(cameras)),
        )
