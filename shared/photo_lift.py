import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import max_pool1d, max_pool2d, normalize, pad

from shared.cameras import Camera
from shared.renderer import SplatTensors, render, render_features, to_tensors
from shared.splats import FLAT_WAVE, Splat, build_splat

STEEPEST_STEP = 4.0
WIDEST_EDGE = 0.012
DISC = 0.75
OPACITY = 0.99
COLOUR_ROUNDS = 10
CLOSE = 0.2


@dataclass(frozen=True)
class PhotoDepth:
    """`depth` is the distance along the viewing axis, 0 where it is not known."""

    photo: np.ndarray
    camera: Camera
    depth: np.ndarray
    sky: np.ndarray
    focal_from: Literal["given", "exif", "guessed"] = "given"


@dataclass(frozen=True)
class Surface:
    """`nearness` is 1 / depth, 0 where the photo shows no clear surface."""

    camera: Camera
    nearness: Tensor
    slopes: Tensor


def rays_of(camera: Camera) -> Tensor:
    column = torch.arange(camera.width, device="cuda") + 0.5 - camera.centre[0]
    line = torch.arange(camera.height, device="cuda") + 0.5 - camera.centre[1]
    across, down = torch.meshgrid(
        column / camera.focal[0], line / camera.focal[1], indexing="xy"
    )
    return torch.stack([across, down, torch.ones_like(across)], dim=-1)


def seen_at(camera: Camera, places: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Returns the column, the line and the depth of places of the world."""
    turn = places.new_tensor(camera.world_to_camera)
    x, y, depth = (places @ turn[:3, :3].T + turn[:3, 3]).unbind(-1)
    column = x / depth * camera.focal[0] + camera.centre[0]
    return column, y / depth * camera.focal[1] + camera.centre[1], depth


def slopes_and_edges(
    nearness: Tensor, kinds: Tensor, focal: float
) -> tuple[Tensor, Tensor]:
    steps = nearness.diff(dim=1)
    limits = STEEPEST_STEP * torch.minimum(nearness[:, 1:], nearness[:, :-1])
    margin = round(WIDEST_EDGE * max(nearness.shape) / 2)

    def sudden(rises: Tensor) -> Tensor:
        size = 2 * margin + 1
        lowest = -max_pool1d(pad(-rises, (margin, margin), "replicate"), size, 1)
        steady = max_pool1d(pad(lowest, (margin, margin), "replicate"), size, 1)
        return (rises - steady) * focal > limits

    rises, falls = sudden(steps.clamp(min=0)), sudden((-steps).clamp(min=0))
    is_broken = rises | falls | (kinds[:, 1:] != kinds[:, :-1])
    steps = steps.masked_fill(is_broken, math.inf)
    before = pad(steps, (1, 0), value=math.inf)
    after = pad(steps, (0, 1), value=math.inf)
    slopes = torch.where(before.abs() < after.abs(), before, after)
    behind = pad(rises, (0, 1)) | pad(falls, (1, 0))
    return slopes.masked_fill(slopes.isinf(), 0), behind


def surface_of(seen: PhotoDepth) -> Surface:
    camera = seen.camera
    depth = torch.from_numpy(seen.depth).cuda()
    is_sky = torch.from_numpy(seen.sky).cuda()
    is_solid = (depth > 0) & ~is_sky
    dome = 10 * depth[is_solid].max()
    nearness = torch.where(is_sky, rays_of(camera).norm(dim=-1) / dome, 1 / depth)
    nearness = nearness.masked_fill(~is_sky & ~is_solid, 0)
    kinds = is_solid + 2 * is_sky
    across, behind_across = slopes_and_edges(nearness, kinds, camera.focal[0])
    down, behind_down = slopes_and_edges(nearness.T, kinds.T, camera.focal[1])
    return Surface(
        camera,
        nearness.masked_fill(behind_across | behind_down.T, 0),
        torch.stack([across, down.T], dim=-1),
    )


def quaternions_of(turns: Tensor) -> Tensor:
    x, y, z = turns.diagonal(dim1=1, dim2=2).unbind(1)
    squares = [1 + x + y + z, 1 + x - y - z, 1 - x + y - z, 1 - x - y + z]
    lower, sums = turns - turns.mT, turns + turns.mT
    around = lower[:, 2, 1], lower[:, 0, 2], lower[:, 1, 0]
    between = sums[:, 0, 1], sums[:, 0, 2], sums[:, 1, 2]
    rows = [
        [squares[0], around[0], around[1], around[2]],
        [around[0], squares[1], between[0], between[1]],
        [around[1], between[0], squares[2], between[2]],
        [around[2], between[1], between[2], squares[3]],
    ]
    table = torch.stack([torch.stack(row, dim=1) for row in rows], dim=1)
    largest = torch.stack(squares, dim=1).argmax(1)
    return normalize(table[torch.arange(len(table), device=table.device), largest])


def discs_along(
    places: Tensor, nearness: Tensor, slopes: Tensor, camera: Camera
) -> tuple[Tensor, Tensor]:
    right = places.new_tensor([1 / camera.focal[0], 0, 0]) - slopes[:, :1] * places
    below = places.new_tensor([0, 1 / camera.focal[1], 0]) - slopes[:, 1:] * places
    mixed = 2 * (right * below).sum(1)
    turn = torch.atan2(mixed, right.square().sum(1) - below.square().sum(1)) / 2
    long = right * turn.cos()[:, None] + below * turn.sin()[:, None]
    short = below * turn.cos()[:, None] - right * turn.sin()[:, None]
    normals = normalize(torch.linalg.cross(below, right), dim=1)
    sides = [normalize(long, dim=1)]
    sides += [torch.linalg.cross(normals, sides[0]), normals]
    thin = torch.full_like(turn, 0.1 / camera.focal[0])
    sizes = [DISC * long.norm(dim=1), DISC * short.norm(dim=1), thin]
    return torch.stack(sizes, dim=1) / nearness, torch.stack(sides, dim=2)


def colours_that_draw(
    photo: Tensor, camera: Camera, discs: SplatTensors, colours: Tensor
) -> Tensor:
    for _ in range(COLOUR_ROUNDS):
        marks = pad(colours, (0, 1), value=1).requires_grad_()
        [drawn], _ = render_features(discs, [camera], marks, "classic")
        seen, alpha = drawn.detach().split([3, 1], dim=-1)
        missing = pad(photo * alpha - seen, (0, 1), value=1)
        [pulled] = torch.autograd.grad(drawn, marks, missing)
        change = pulled[:, :3] / pulled[:, 3:].clamp(min=1e-3)
        colours = (colours + change).clamp(0, 1)
    return colours


def lift_photo(seen: PhotoDepth) -> Splat:
    camera, surface = seen.camera, surface_of(seen)
    kept = surface.nearness > 0
    line, column = kept.nonzero(as_tuple=True)
    nearness = surface.nearness[kept][:, None]
    places = rays_of(camera)[kept] / nearness
    sizes, axes = discs_along(places, nearness, surface.slopes[kept], camera)

    to_world = places.new_tensor(np.linalg.inv(camera.world_to_camera))
    discs = SplatTensors(
        places @ to_world[:3, :3].T + to_world[:3, 3],
        sizes,
        quaternions_of(to_world[:3, :3] @ axes),
        torch.full_like(sizes[:, 0], OPACITY),
        torch.zeros_like(sizes[:, None]),
    )
    photo = torch.from_numpy(seen.photo).cuda().float() / 255
    colours = colours_that_draw(photo, camera, discs, photo[kept])
    splat = build_splat(
        discs.positions.cpu().numpy(),
        discs.sizes.log().cpu().numpy(),
        discs.rotations.cpu().numpy(),
        discs.opacities.logit().cpu().numpy(),
        ((colours - 0.5) / FLAT_WAVE)[:, None].cpu().numpy(),
    )
    origins = [("photo", "<u4"), ("pixel_x", "<u2"), ("pixel_y", "<u2")]
    table = np.zeros(len(splat), [*splat.table.dtype.descr, *origins])
    table[list(splat.names)] = splat.table
    table["pixel_x"], table["pixel_y"] = column.cpu().numpy(), line.cpu().numpy()
    return replace(splat, table=table).with_drawing("classic")


def lift_photos(photos: Sequence[PhotoDepth]) -> Splat:
    """Puts photos of one place into one splat of thin discs, one per pixel.

    Every photo after the first adds only what the ones before it leave unknown.
    The columns `photo`, `pixel_x` and `pixel_y` say where each disc comes from.
    """
    whole = lift_photo(photos[0])
    for number, seen in enumerate(photos[1:], start=1):
        _, known = look_from(whole, photos[:number], seen.camera)
        table = lift_photo(seen).table
        added = table[~known[table["pixel_y"], table["pixel_x"]]]
        added["photo"] = number
        whole = whole.with_rows_of(Splat(added))
    return whole


def without_specks(surface: Surface) -> Surface:
    """Leaves out what is narrower than three pixels, mostly single wrong depths."""
    lowest = -max_pool2d(-surface.nearness[None], 3, 1, 1)
    return replace(surface, nearness=max_pool2d(lowest, 3, 1, 1)[0])


def distance_behind(surface: Surface, places: Tensor) -> Tensor:
    """Measures how far behind a surface places are, as a share of its depth.

    It is infinite where the photo shows no clear surface.
    """
    camera = surface.camera
    column, line, depth = seen_at(camera, places)
    is_inside = (column >= 0) & (line >= 0) & (depth > 0)
    is_inside &= (column < camera.width) & (line < camera.height)
    pixel = line.where(is_inside, 0).long(), column.where(is_inside, 0).long()
    nearness = surface.nearness[pixel].where(is_inside, 0)
    return (depth * nearness - 1).where(nearness > 0, math.inf)


def passes_close_behind(
    surfaces: Sequence[Surface], camera: Camera, depth: Tensor
) -> Tensor:
    """Finds the rays of a view that pass close behind something in a photo.

    `depth` is where each ray ends. The side of the thing that no photo shows can be
    in the way there, so nobody knows what these rays see.
    """
    rays = rays_of(camera).flatten(0, 1)
    to_world = rays.new_tensor(np.linalg.inv(camera.world_to_camera))
    directions = rays @ to_world[:3, :3].T
    ends = 1 / depth.flatten()
    is_close = torch.zeros_like(ends, dtype=torch.bool)
    for surface in surfaces:
        lens = surface.camera
        turn = rays.new_tensor(lens.world_to_camera) @ to_world
        eye, forward = turn[:3, 3], rays @ turn[:3, :3].T
        (across, down), (middle_x, middle_y) = lens.focal, lens.centre
        borders = rays.new_tensor(
            [
                [across, 0, middle_x],
                [-across, 0, lens.width - middle_x],
                [0, down, middle_y],
                [0, -down, lens.height - middle_y],
                [0, 0, 1],
            ]
        )
        change = borders @ eye
        change[4] -= 1 / surface.nearness.max()
        crossings = -(forward @ borders.T) / change
        first = crossings.where(change > 0, 0).amax(1).maximum(ends)
        last = crossings.where(change < 0, math.inf).amin(1).minimum(20 * ends)
        start, stop = (forward + eye * near[:, None] for near in (first, last))
        path = stop[:, :2] / stop[:, 2:] - start[:, :2] / start[:, 2:]
        lengths = (path * path.new_tensor(lens.focal)).norm(dim=1)
        lengths = lengths.where(last > first, 0)
        for part in lengths.argsort()[(lengths == 0).sum() :].split(50_000):
            steps = math.ceil(lengths[part[-1]].item() / 2)
            share = (torch.arange(steps, device="cuda")[:, None] + 0.5) / steps
            weight = share * start[part, 2]
            weight = weight / (weight + (1 - share) * stop[part, 2])
            near = first[part].lerp(last[part], weight)
            places = to_world[:3, 3] + directions[part] / near[..., None]
            behind = distance_behind(surface, places)
            hidden = (behind > 0.02) & (behind < CLOSE)
            for other in surfaces:
                if other is not surface:
                    hidden &= distance_behind(other, places) > 0.02
            is_close[part] |= hidden.any(0)
    return is_close.view_as(depth)


def look_from(
    splat: Splat, photos: Sequence[PhotoDepth], camera: Camera, drawing: str = "classic"
) -> tuple[np.ndarray, np.ndarray]:
    """Draws lifted photos from another camera.

    Returns the picture and a mask of the pixels that `photos` know. All others are
    pure green.
    """
    view = render(to_tensors(splat), camera, drawing)
    surfaces = [without_specks(surface_of(seen)) for seen in photos]
    known = view.alpha >= 0.95
    known &= ~passes_close_behind(surfaces, camera, view.depth * known)
    colour = (view.colour / view.alpha.clamp(min=0.95)[..., None]).clamp(0, 1)
    picture = (colour * 255).round().byte()
    picture[~known] = picture.new_tensor([0, 255, 0])
    return picture.cpu().numpy(), known.cpu().numpy()
