import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import Any

import numpy as np
import torch
from gsplat import rasterization
from gsplat.cuda._wrapper import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    rasterize_top_contributing_gaussian_ids,
    spherical_harmonics,
)
from gsplat.utils import normalized_quat_to_rotmat
from torch import Tensor
from torch.nn.functional import normalize, pad
from torch.utils.checkpoint import checkpoint

from shared.cameras import Camera
from shared.splats import POSITION, ROTATION, SIZE, Splat, SplatFileError

AS_TRAINED = "as-trained"
TILE = 8
WIDEST = 512 / math.sqrt(8)
MAX_PIECE = 2**25


@dataclass(frozen=True)
class SplatTensors:
    positions: Tensor
    sizes: Tensor
    rotations: Tensor
    opacities: Tensor
    harmonics: Tensor
    trained_with: str = "classic"

    def pick(self, rows: Tensor) -> "SplatTensors":
        return replace(
            self,
            positions=self.positions[rows],
            sizes=self.sizes[rows],
            rotations=self.rotations[rows],
            opacities=self.opacities[rows],
            harmonics=self.harmonics[rows],
        )


@dataclass(frozen=True)
class Rendering:
    drawing: str
    colour: Tensor
    alpha: Tensor
    depth: Tensor
    normals: Tensor
    features: Tensor
    rows: Tensor
    weights: Tensor


@dataclass(frozen=True)
class Ellipses:
    xx: Tensor
    xy: Tensor
    yy: Tensor
    determinants: Tensor

    def scaled(self, by: Tensor) -> "Ellipses":
        return Ellipses(
            self.xx * by**2, self.xy * by**2, self.yy * by**2, self.determinants * by**4
        )

    def widened(self, by: float) -> "Ellipses":
        return Ellipses(
            self.xx + by,
            self.xy,
            self.yy + by,
            self.determinants + by * (self.xx + self.yy) + by**2,
        )

    def limited(self, longest: float) -> "Ellipses":
        middle = (self.xx + self.yy) / 2
        difference = ((self.xx - self.yy) / 2) ** 2 + self.xy**2
        long = middle + difference.clamp(min=1e-12).sqrt()
        short = self.determinants / long
        new_long, new_short = long.clamp(max=longest**2), short.clamp(max=longest**2)
        stretch = (new_long - new_short) / (long - short).clamp(min=1e-6)
        rest = new_short - stretch * short
        return Ellipses(
            stretch * self.xx + rest,
            stretch * self.xy,
            stretch * self.yy + rest,
            new_long * new_short,
        )

    def inverses(self) -> Tensor:
        entries = torch.stack([self.yy, -2 * self.xy, self.xx], dim=1)
        return entries / self.determinants[:, None]


@dataclass(frozen=True)
class Projection:
    rows: Tensor
    seen: Tensor
    centres: Tensor
    ellipses: Ellipses


@dataclass(frozen=True)
class Footprints:
    rows: Tensor
    distances: Tensor
    centres: Tensor
    reaches: Tensor
    inverses: Tensor
    opacities: Tensor
    cores: Tensor

    def pick(self, places: Tensor) -> "Footprints":
        return Footprints(
            *(getattr(self, field.name)[places] for field in fields(Footprints))
        )


type Drawn = tuple[Tensor, Tensor, Tensor]


def to_tensors(splat: Splat, device: str = "cuda") -> SplatTensors:
    trained_with = splat.drawing or "classic"
    if trained_with not in DRAWINGS:
        raise SplatFileError(
            f"This splat was trained with the drawing setting {trained_with[:40]!r}, "
            "which we do not know."
        )
    with np.errstate(over="ignore"):
        sizes = np.exp(splat.columns(SIZE))
    rotations = splat.columns(ROTATION)
    table = np.concatenate(
        [
            splat.columns(POSITION),
            sizes,
            rotations,
            splat.opacities()[:, None],
            splat.harmonics().reshape(len(splat), -1),
        ],
        axis=1,
        dtype=np.float32,
    )
    broken = ~np.isfinite(table).all(axis=1) | ~rotations.any(axis=1)
    table[broken] = 0
    table[broken, 6] = 1
    positions, sizes, rotations, opacities, harmonics = (
        torch.from_numpy(table).to(device).split([3, 3, 4, 1, table.shape[1] - 11], 1)
    )
    return SplatTensors(
        positions,
        sizes,
        rotations,
        opacities[:, 0],
        harmonics.reshape(len(splat), -1, 3),
        trained_with,
    )


def world_to_camera(splat: SplatTensors, camera: Camera) -> Tensor:
    return splat.positions.new_tensor(camera.world_to_camera)


def seen_by(cameras: Sequence[Camera], like: Tensor) -> dict[str, Any]:
    [(width, height)] = {(camera.width, camera.height) for camera in cameras}
    places = [camera.world_to_camera for camera in cameras]
    lenses = [
        [
            [camera.focal[0], 0, camera.centre[0]],
            [0, camera.focal[1], camera.centre[1]],
            [0, 0, 1],
        ]
        for camera in cameras
    ]
    return {
        "viewmats": like.new_tensor(np.stack(places)),
        "Ks": like.new_tensor(lenses),
        "width": width,
        "height": height,
    }


def padded(values: Tensor) -> Tensor:
    count = values.shape[1]
    compiled = max(count, 3) if count <= 4 else 8 * math.ceil(count / 8)
    return pad(values, (0, compiled - count))


def draw_with_gsplat(
    splat: SplatTensors,
    cameras: Sequence[Camera],
    values: Tensor,
    strongest: int,
    rasterize: Callable[..., tuple[Tensor, Tensor, dict[str, Any]]],
) -> Drawn:
    pictures, alphas, meta = rasterize(
        splat.positions,
        splat.rotations,
        splat.sizes,
        splat.opacities,
        padded(values),
        **seen_by(cameras, splat.positions),
    )
    blended = torch.cat([pictures[..., : values.shape[1]], alphas], dim=-1)
    if strongest == 0:
        nothing = (*blended.shape[:-1], 0)
        return blended, meta["gaussian_ids"].new_empty(nothing), blended[..., :0]
    places, weights = rasterize_top_contributing_gaussian_ids(
        meta["means2d"],
        meta["conics"],
        meta["opacities"],
        meta["isect_offsets"],
        meta["flatten_ids"],
        meta["width"],
        meta["height"],
        meta["tile_size"],
        strongest,
    )
    rows = pad(meta["gaussian_ids"], (0, 1), value=-1)[places.long()]
    return blended, rows, weights


def limit_sizes(inverses: Tensor, longest: float) -> Tensor:
    xx, xy, yy = inverses.unbind(-1)
    middle = (xx + yy) / 2
    spread = (((xx - yy) / 2) ** 2 + xy**2).clamp(min=1e-12).sqrt()
    long, short = middle - spread, middle + spread
    new_long, new_short = (axis.clamp(min=1 / longest**2) for axis in (long, short))
    stretch = (new_short - new_long) / (2 * spread)
    rest = new_long - stretch * long
    return torch.stack([stretch * xx + rest, stretch * xy, stretch * yy + rest], dim=-1)


def draw_like_web_viewer(
    splat: SplatTensors, camera: Camera, values: Tensor, strongest: int
) -> Drawn:
    size, tile = (camera.width, camera.height), 16
    opacities = splat.opacities.clamp(max=1)
    radii, centres, _, inverses, kept = fully_fused_projection(
        splat.positions,
        None,
        splat.rotations,
        splat.sizes,
        **seen_by([camera], splat.positions),
        eps2d=0.3,
        near_plane=0.1,
        calc_compensations=True,
        opacities=opacities,
    )
    half_size = centres.new_tensor(size) / 2
    is_near = ((centres - half_size).abs() <= 1.4 * half_size).all(-1, keepdim=True)
    eye = splat.positions.new_tensor(camera.position)
    shapes = centres, limit_sizes(inverses, WIDEST), opacities * kept
    columns, lines = (math.ceil(length / tile) for length in size)
    _, places, rows = isect_tiles(
        centres,
        radii * is_near,
        (splat.positions - eye).norm(dim=1)[None],
        tile,
        columns,
        lines,
        conics=shapes[1],
        opacities=shapes[2],
    )
    lists = isect_offset_encode(places, 1, columns, lines), rows
    pictures, alphas = zip(
        *(
            rasterize_to_pixels(
                *shapes[:2], padded(piece)[None], shapes[2], *size, tile, *lists
            )
            for piece in values.split(32, dim=1)
        ),
        strict=True,
    )
    picture = torch.cat(pictures, dim=-1)[0, :, :, : values.shape[1]]
    blended = torch.cat([picture, alphas[0][0]], dim=-1)
    if strongest == 0:
        return blended, rows.new_empty((*size[::-1], 0)), blended[..., :0]
    [chosen], [weights] = rasterize_top_contributing_gaussian_ids(
        *shapes, *lists, *size, tile, strongest
    )
    return blended, chosen.long(), weights


def project(
    splat: SplatTensors, camera: Camera, near: float, widest_ratio: float
) -> Projection:
    to_camera = world_to_camera(splat, camera)
    seen = splat.positions @ to_camera[:3, :3].T + to_camera[:3, 3]
    rows = ((seen[:, 2] > near) & (splat.opacities > 0)).nonzero()[:, 0]
    seen = seen[rows]
    focal = seen.new_tensor(camera.focal)
    ratios = seen[:, :2] / seen[:, 2:]
    limits = widest_ratio * seen.new_tensor([camera.width, camera.height]) / 2 / focal
    bounded = torch.minimum(torch.maximum(ratios, -limits), limits)
    turned = normalized_quat_to_rotmat(normalize(splat.rotations[rows], dim=1))
    axes = to_camera[:3, :3] @ turned * splat.sizes[rows, None]
    spread = axes[:, :2] - bounded[:, :, None] * axes[:, 2:]
    across, down = (spread * (focal / seen[:, 2:])[:, :, None]).unbind(1)
    return Projection(
        rows,
        seen,
        ratios * focal + seen.new_tensor(camera.centre),
        Ellipses(
            across.square().sum(1),
            (across * down).sum(1),
            down.square().sum(1),
            torch.linalg.cross(across, down).square().sum(1),
        ),
    )


def kept_light(sharp: Ellipses, blurred: Ellipses) -> Tensor:
    return (sharp.determinants / blurred.determinants).clamp(min=1e-12).sqrt()


def web_viewer_footprints(splat: SplatTensors, camera: Camera) -> Footprints:
    projection = project(splat, camera, near=0.1, widest_ratio=math.inf)
    blurred = projection.ellipses.widened(0.3)
    opacities = splat.opacities[projection.rows].clamp(max=1)
    opacities = opacities * kept_light(projection.ellipses, blurred)
    drawn = blurred.limited(WIDEST)
    half_size = opacities.new_tensor([camera.width, camera.height]) / 2
    is_near = (projection.centres - half_size).abs() <= 1.4 * half_size
    footprints = Footprints(
        projection.rows,
        projection.seen.norm(dim=1),
        projection.centres,
        (8 * torch.stack([drawn.xx, drawn.yy], dim=1)).sqrt(),
        drawn.inverses(),
        opacities,
        torch.zeros_like(opacities),
    )
    return footprints.pick(is_near.all(1) & (opacities >= 0.5 / 255))


def web_viewer_alphas(squares: Tensor, opacities: Tensor, cores: Tensor) -> Tensor:
    alphas = opacities * torch.exp(-squares / 2)
    return alphas * ((squares <= 8) & (alphas >= 0.5 / 255))


def opaque_cores(opacities: Tensor) -> Tensor:
    fade = math.exp(-4.5)
    linear = math.sqrt(math.pi / 2) / 3 * math.erf(3 / math.sqrt(2)) - fade
    constant = (1 - fade) / 9 - fade / 2
    square = (1 - fade) / 2 - linear + constant
    offset = (linear - 2 * constant) / (2 * square)
    excess = opacities.clamp(1, 1.5625) - 1
    return 3 * ((offset**2 + constant / square * excess).sqrt() - offset)


def converter_footprints(splat: SplatTensors, camera: Camera) -> Footprints:
    projection = project(splat, camera, near=0.2, widest_ratio=1.3)
    opacities = splat.opacities[projection.rows]
    if splat.trained_with == "antialiased":
        blurred = projection.ellipses.widened(0.1)
        opacities = opacities * kept_light(projection.ellipses, blurred)
    else:
        blurred = projection.ellipses.widened(0.3)
    middle = (blurred.xx + blurred.yy) / 2
    spread = (middle**2 - blurred.determinants).clamp(min=0.1).sqrt()
    radii = 3 * (middle + spread).sqrt()
    shrink = (min(camera.width, camera.height) / radii).clamp(max=1)
    return Footprints(
        projection.rows,
        projection.seen[:, 2],
        projection.centres,
        (radii * shrink).ceil()[:, None].expand(-1, 2),
        blurred.scaled(shrink).inverses(),
        opacities.clamp(max=1),
        opaque_cores(opacities),
    )


def converter_alphas(squares: Tensor, opacities: Tensor, cores: Tensor) -> Tensor:
    distances = squares.clamp(min=1e-12).sqrt()
    outside = (distances - cores).clamp(min=0) / (1 - cores / 3)
    alphas = opacities * (torch.exp(-(outside**2) / 2) - math.exp(-4.5))
    return alphas.clamp(max=0.99) * (alphas >= 1 / 255)


def tile_lists(
    footprints: Footprints, columns: int, lines: int
) -> tuple[Tensor, Tensor]:
    last_tile = footprints.rows.new_tensor([columns - 1, lines - 1])
    first = ((footprints.centres - footprints.reaches) / TILE).floor().long()
    last = ((footprints.centres + footprints.reaches) / TILE).floor().long()
    first = first.clamp(min=0)
    spans = (torch.minimum(last, last_tile) - first + 1).clamp(min=0)
    counts = spans.prod(1)
    members = torch.arange(len(counts), device=counts.device).repeat_interleave(counts)
    steps = torch.arange(len(members), device=counts.device)
    steps = steps - (counts.cumsum(0) - counts)[members]
    across = spans[members, 0]
    tiles = (first[members, 1] + steps // across) * columns
    tiles = tiles + first[members, 0] + steps % across
    tiles, order = tiles.sort(stable=True)
    return members[order], torch.bincount(tiles, minlength=columns * lines)


def draw_by_rule(
    splat: SplatTensors,
    camera: Camera,
    values: Tensor,
    strongest: int,
    find_footprints: Callable[[SplatTensors, Camera], Footprints],
    find_alphas: Callable[[Tensor, Tensor, Tensor], Tensor],
) -> Drawn:
    footprints = find_footprints(splat, camera)
    footprints = footprints.pick(footprints.distances.argsort())
    values = values[footprints.rows]
    columns, lines = math.ceil(camera.width / TILE), math.ceil(camera.height / TILE)
    members, lengths = tile_lists(footprints, columns, lines)
    starts = lengths.cumsum(0) - lengths
    middles = torch.arange(TILE, device=values.device) + 0.5
    pixels = torch.cartesian_prod(middles, middles).flip(1)

    def draw_tiles(tiles: Tensor, longest: int) -> Drawn:
        steps = torch.arange(longest, device=tiles.device)
        real = steps < lengths[tiles, None]
        here = members[(starts[tiles, None] + steps).clamp(max=len(members) - 1)]
        shown = footprints.pick(here[:, None])
        corners = TILE * torch.stack([tiles % columns, tiles // columns], dim=1)
        offsets = (corners[:, None] + pixels)[:, :, None] - shown.centres
        x, y = offsets.unbind(-1)
        xx, xy, yy = shown.inverses.unbind(-1)
        squares = xx * x**2 + xy * x * y + yy * y**2
        inside = real[:, None] & (offsets.abs() <= shown.reaches).all(-1)
        alphas = find_alphas(squares, shown.opacities, shown.cores) * inside
        light = (1 - alphas).cumprod(-1)
        weights = alphas * pad(light[..., :-1], (1, 0), value=1)
        blended = torch.cat([weights @ values[here], weights.sum(-1, True)], dim=-1)

        with torch.no_grad():
            heaviest, places = weights.topk(min(strongest, longest))
            places = torch.where(heaviest > 0, places, longest).sort().values
            rows = pad(shown.rows, (0, 1), value=-1).expand(-1, TILE**2, -1)
            missing = (0, strongest - places.shape[-1])
            return (
                blended,
                pad(rows.gather(-1, places), missing, value=-1),
                pad(pad(weights, (0, 1)).gather(-1, places), missing),
            )

    lengths_down, tiles_down = lengths.sort(descending=True)
    longest_first = lengths_down.tolist()
    filled = int(lengths.count_nonzero())
    pieces: list[Drawn] = []
    begin = 0
    while begin < filled:
        longest = longest_first[begin]
        end = min(filled, begin + max(1, MAX_PIECE // (longest * TILE**2)))
        pieces.append(
            checkpoint(
                draw_tiles,
                tiles_down[begin:end],
                longest,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        )
        begin = end
    empty = (len(tiles_down) - filled, TILE**2)
    pieces.append(
        (
            values.new_zeros(*empty, values.shape[1] + 1),
            members.new_full((*empty, strongest), -1),
            values.new_zeros(*empty, strongest),
        )
    )
    back = tiles_down.argsort()

    def picture(parts: Sequence[Tensor]) -> Tensor:
        by_tile = torch.cat(list(parts))[back]
        by_tile = by_tile.reshape(lines, columns, TILE, TILE, parts[0].shape[-1])
        whole = by_tile.transpose(1, 2).flatten(0, 1).flatten(1, 2)
        return whole[: camera.height, : camera.width]

    blended, rows, weights = zip(*pieces, strict=True)
    return picture(blended), picture(rows), picture(weights)


def draw_each(
    splat: SplatTensors,
    cameras: Sequence[Camera],
    values: Tensor,
    strongest: int,
    draw: Callable[[SplatTensors, Camera, Tensor, int], Drawn],
) -> Drawn:
    drawn = [draw(splat, camera, values, strongest) for camera in cameras]
    blended, rows, weights = zip(*drawn, strict=True)
    return torch.stack(blended), torch.stack(rows), torch.stack(weights)


RASTERIZERS = {
    "classic": partial(
        rasterization, rasterize_mode="classic", eps2d=0.3, near_plane=0.01
    ),
    "antialiased": partial(
        rasterization, rasterize_mode="antialiased", eps2d=0.1, near_plane=0.2
    ),
}
DRAWINGS: dict[str, Callable[[SplatTensors, Sequence[Camera], Tensor, int], Drawn]] = {
    **{
        name: partial(draw_with_gsplat, rasterize=rasterize)
        for name, rasterize in RASTERIZERS.items()
    },
    "web-viewer-fast": partial(draw_each, draw=draw_like_web_viewer),
    "web-viewer": partial(
        draw_each,
        draw=partial(
            draw_by_rule,
            find_footprints=web_viewer_footprints,
            find_alphas=web_viewer_alphas,
        ),
    ),
    "converter": partial(
        draw_each,
        draw=partial(
            draw_by_rule,
            find_footprints=converter_footprints,
            find_alphas=converter_alphas,
        ),
    ),
}


def seen_colours(splat: SplatTensors, to_camera: Tensor) -> Tensor:
    degree = math.isqrt(splat.harmonics.shape[1]) - 1
    waves = spherical_harmonics(
        degree, splat.positions, to_camera[None], splat.harmonics
    )
    return waves[0] + 0.5


def seen_normals(splat: SplatTensors, eye: Tensor) -> Tensor:
    axes = normalized_quat_to_rotmat(normalize(splat.rotations, dim=1))
    shortest = splat.sizes.argmin(1)
    normals = axes[torch.arange(len(axes), device=axes.device), :, shortest]
    faces_away = ((eye - splat.positions) * normals).sum(1, True) < 0
    return torch.where(faces_away, -normals, normals)


def render(
    splat: SplatTensors,
    camera: Camera,
    drawing: str = AS_TRAINED,
    background: Sequence[float] = (0, 0, 0),
    features: Tensor | None = None,
    strongest: int = 0,
) -> Rendering:
    drawing = splat.trained_with if drawing == AS_TRAINED else drawing
    to_camera = world_to_camera(splat, camera)
    values = [
        seen_colours(splat, to_camera).clamp(min=0),
        (splat.positions @ to_camera[2, :3] + to_camera[2, 3])[:, None],
        seen_normals(splat, to_camera.new_tensor(camera.position)),
        *([] if features is None else [features]),
    ]
    [blended], [rows], [weights] = DRAWINGS[drawing](
        splat, [camera], torch.cat(values, dim=1), strongest
    )
    colour, depth, normals, features, alpha = blended.split(
        [3, 1, 3, blended.shape[-1] - 8, 1], dim=-1
    )
    return Rendering(
        drawing,
        colour + (1 - alpha) * colour.new_tensor(background),
        alpha[..., 0],
        (depth / alpha.clamp(min=1e-10))[..., 0],
        normalize(normals, dim=-1),
        features,
        rows,
        weights,
    )


def render_features(
    splat: SplatTensors,
    cameras: Sequence[Camera],
    features: Tensor,
    drawing: str = AS_TRAINED,
) -> tuple[Tensor, Tensor]:
    drawing = splat.trained_with if drawing == AS_TRAINED else drawing
    blended, _, _ = DRAWINGS[drawing](splat, cameras, features, 0)
    return blended[..., :-1], blended[..., -1]


def render_colour(
    splat: SplatTensors,
    camera: Camera,
    drawing: str = AS_TRAINED,
    background: Sequence[float] = (0, 0, 0),
) -> Tensor:
    colours = seen_colours(splat, world_to_camera(splat, camera)).clamp(min=0)
    [colour], [alpha] = render_features(splat, [camera], colours, drawing)
    return colour + (1 - alpha[..., None]) * colour.new_tensor(background)
