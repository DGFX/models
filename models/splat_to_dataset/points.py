from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from shared.cameras import FEATURE, POINT, SIGHTING

SAME_POINT = 0.01
MOST_SIGHTINGS = 8


@dataclass(frozen=True)
class DepthView:
    """The safe depth of one photo, 0 where there is none, and its colours as bytes."""

    pose: torch.Tensor
    lens: torch.Tensor
    depth: torch.Tensor
    photo: torch.Tensor


@dataclass(frozen=True)
class StartPoints:
    points: np.ndarray
    sightings: np.ndarray
    features: list[np.ndarray]


def lift(view: DepthView, count: int, generator: torch.Generator) -> torch.Tensor:
    """Random points on what the photo shows, as x, y, z, red, green, blue."""
    pixels = (view.depth > 0).flatten().nonzero()[:, 0]
    if len(pixels) == 0:
        return torch.zeros((0, 6), device=view.depth.device)
    chosen = torch.randint(len(pixels), (count,), generator=generator)
    pixels = pixels[chosen.to(pixels.device)]
    width = view.depth.shape[1]
    places = torch.stack([pixels % width, pixels // width], 1) + 0.5
    rays = (places - view.lens[:2, 2]) / view.lens.diagonal()[:2]
    depth = view.depth.flatten()[pixels][:, None]
    in_camera = torch.cat([rays * depth, depth], 1)
    points = (in_camera - view.pose[:3, 3]) @ view.pose[:3, :3]
    return torch.cat([points, view.photo.reshape(-1, 3)[pixels].float()], 1)


def seen_in(view: DepthView, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    in_camera = points @ view.pose[:3, :3].T + view.pose[:3, 3]
    depth = in_camera[:, 2]
    places = in_camera[:, :2] / depth[:, None].clamp(min=1e-6)
    places = places * view.lens.diagonal()[:2] + view.lens[:2, 2]
    height, width = view.depth.shape
    limits = torch.tensor([width, height], device=points.device)
    inside = (depth > 0) & ((places >= 0) & (places < limits)).all(1)
    pixels = places.long().clamp(min=0).minimum(limits - 1)
    there = view.depth[pixels[:, 1], pixels[:, 0]]
    rows = (inside & ((there - depth).abs() < SAME_POINT * there)).nonzero()[:, 0]
    return rows, places[rows]


def points_from_depth(
    views: Sequence[DepthView], count: int, generator: torch.Generator
) -> StartPoints:
    """Points that at least two photos agree on, with the photos that show them."""
    lifted = torch.cat(
        [lift(view, count // len(views) + 1, generator) for view in views]
    )
    found = [seen_in(view, lifted[:, :3]) for view in views]
    photos = torch.cat(
        [torch.full_like(rows, number) for number, (rows, _) in enumerate(found)]
    )
    rows = torch.cat([rows for rows, _ in found])
    places = torch.cat([places for _, places in found])
    mixed = torch.randperm(len(rows), generator=generator).to(rows.device)
    order = mixed[rows[mixed].argsort(stable=True)]
    counts = rows.bincount(minlength=len(lifted))
    starts = counts.cumsum(0) - counts
    rank = torch.arange(len(rows), device=rows.device) - starts[rows[order]]
    kept = order[(rank < MOST_SIGHTINGS) & (counts[rows[order]] > 1)]
    kept = kept[(rows[kept] * len(views) + photos[kept]).argsort()]
    numbers, new_rows = rows[kept].unique(return_inverse=True)
    points = np.zeros(len(numbers), POINT)
    points["id"] = np.arange(1, len(numbers) + 1)
    points["position"] = lifted[numbers, :3].cpu().numpy()
    points["colour"] = lifted[numbers, 3:].byte().cpu().numpy()
    points["sightings"] = new_rows.bincount().cpu().numpy()
    sightings = np.zeros(len(kept), SIGHTING)
    sightings["photo"] = photos[kept].cpu().numpy() + 1
    features = np.zeros(len(kept), FEATURE)
    features["x"], features["y"] = places[kept].double().cpu().numpy().T
    features["point"] = new_rows.cpu().numpy() + 1
    by_photo = np.argsort(sightings["photo"], kind="stable")
    ends = np.bincount(sightings["photo"], minlength=len(views) + 1).cumsum()
    sightings["feature"][by_photo] = (
        np.arange(len(kept)) - ends[sightings["photo"][by_photo] - 1]
    )
    return StartPoints(points, sightings, np.split(features[by_photo], ends[1:-1]))
