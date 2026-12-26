import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from models.fill_and_repair.pairs import GREEN, Pair

# Places that show no people and no number plates, with their split in data/scenes.csv.
PLACES = {
    "5abc2506b53b042ead637d86": "train",
    "5acf8ca0f3d8a750097e4b15": "train",
    "5adc6bd52430a05ecb2ffb85": "train",
    "5bfd0f32ec61ca1dd69dc77b": "train",
    "5c20ca3a0843bc542d94e3e2": "train",
    "5b6e716d67b396324c2d77cb": "train",
    "5bff3c5cfe0ea555e6bcbf3a": "train",
    "5c34529873a8df509ae57b58": "val",
    "5c1dbf200843bc542d8ef8c4": "train",
    "5bce7ac9ca24970bce4934b6": "train",
}
DAMAGE = ("floaters", "needles", "blur", "ghosts", "holes")


@dataclass(frozen=True)
class View:
    photo: Image.Image
    depth: torch.Tensor
    lens: torch.Tensor
    from_world: torch.Tensor


@dataclass(frozen=True)
class Move:
    """A photo moved into another view by the exact depth of that view."""

    photo: Image.Image
    unseen: Image.Image
    share_seen: float
    closest_crop: tuple[float, float, float, float]


def read_view(scene: Path, cameras: pycolmap.Reconstruction, image_id: int) -> View:
    image = cameras.images[image_id]
    photo = Image.open(scene / "images" / image.name).convert("RGB")
    depth = Image.open(scene / "depth" / f"{image.name}.tif")
    from_world = np.vstack([image.cam_from_world().matrix(), [0, 0, 0, 1]])
    return View(
        photo,
        torch.from_numpy(np.array(depth.resize(photo.size, Image.Resampling.NEAREST))),
        torch.from_numpy(cameras.cameras[image.camera_id].calibration_matrix()),
        torch.from_numpy(from_world),
    )


def middle(size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    side = min(size)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def move(other: View, view: View) -> Move:
    width, height = view.photo.size
    y, x = torch.meshgrid(
        torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij"
    )
    depth = view.depth.double().flatten()
    pixels = torch.stack([x, y, torch.ones_like(x)]).double().flatten(1)
    points = torch.vstack([torch.linalg.inv(view.lens) @ pixels * depth, depth**0])
    there = (other.from_world @ torch.linalg.inv(view.from_world) @ points)[:3]
    distance = there[2].clamp_min(1e-6)
    right, down = (other.lens @ there)[:2] / distance
    places = torch.stack([2 * right / width - 1, 2 * down / height - 1], dim=-1)
    grid = places.view(1, height, width, 2).float()
    other_photo = torch.from_numpy(np.array(other.photo)).permute(2, 0, 1)[None].float()
    colours = F.grid_sample(other_photo, grid, align_corners=False)[0]
    other_depth = F.grid_sample(
        other.depth[None, None], grid, mode="nearest", align_corners=False
    ).flatten()
    seen = (
        (depth > 0)
        & (there[2] > 0)
        & (places.abs() < 1).all(dim=-1)
        & ((other_depth - distance).abs() < 0.01 * distance)
    ).view(height, width)
    # Single pixels are missed where a surface is seen at a flat angle.
    unseen = Image.fromarray(255 * (~seen).byte().numpy())
    unseen = unseen.filter(ImageFilter.MedianFilter(7))

    left, top, right_end, bottom = middle(view.photo.size)
    inside = torch.zeros(height, width, dtype=torch.bool)
    inside[top:bottom, left:right_end] = True
    chosen = (inside & seen).flatten()
    if chosen.sum() < 1000:
        return Move(other.photo, unseen, 0.0, (0, 0, width, height))
    # The clean view is cut so that things are about as large in it as in this view.
    scale = (depth[chosen].median() / distance[chosen].median()).item() ** -1
    side = min(height, max(height / 2, (bottom - top) * scale))
    centre_x, centre_y = right[chosen].median().item(), down[chosen].median().item()
    crop_left = min(max(centre_x - side / 2, 0), width - side)
    crop_top = min(max(centre_y - side / 2, 0), height - side)
    return Move(
        Image.fromarray(colours.round().byte().permute(1, 2, 0).numpy()),
        unseen,
        chosen.sum().item() / inside.sum().item(),
        (crop_left, crop_top, crop_left + side, crop_top + side),
    )


def choose_views(scene: Path, luck: random.Random) -> tuple[View, list[View]]:
    """Picks the photo with the most depth in its middle, and up to eight near it."""
    cameras = pycolmap.Reconstruction(scene / "sparse" / "0")
    views = {
        image_id: read_view(scene, cameras, image_id)
        for image_id in luck.sample(sorted(cameras.images), 12)
    }
    left, top, right, bottom = middle(next(iter(views.values())).photo.size)

    def share_with_depth(image_id: int) -> float:
        depth = views[image_id].depth[top:bottom, left:right]
        return (depth > 0).float().mean().item()

    image_id = max(views, key=share_with_depth)
    view = views[image_id]
    depth = view.depth[top:bottom, left:right]
    to_world = torch.linalg.inv(view.from_world)
    target = (
        to_world @ torch.tensor([0, 0, depth[depth > 0].median().item(), 1.0]).double()
    )

    def angle(other_id: int) -> float:
        matrix = cameras.images[other_id].cam_from_world().inverse().matrix()
        ways = [
            position - target[:3]
            for position in (torch.from_numpy(matrix)[:3, 3], to_world[:3, 3])
        ]
        return math.degrees(torch.acos(torch.cosine_similarity(*ways, dim=0)).item())

    far_enough = [i for i in cameras.images if i != image_id and 8 < angle(i) < 45]
    near = sorted(far_enough, key=angle)[:8]
    return view, [read_view(scene, cameras, other) for other in near]


def paint_mask(side: int, share: float, luck: random.Random) -> Image.Image:
    """Paints strokes with a round brush until they cover this share of the picture."""
    mask = Image.new("L", (side, side))
    draw = ImageDraw.Draw(mask)
    while np.asarray(mask).mean() < 255 * share:
        x, y = (luck.uniform(0.15, 0.85) * side for _ in range(2))
        radius = luck.uniform(0.05, 0.1) * side
        for _ in range(4):
            next_x = min(max(x + luck.uniform(-0.2, 0.2) * side, radius), side - radius)
            next_y = min(max(y + luck.uniform(-0.2, 0.2) * side, radius), side - radius)
            draw.line((x, y, next_x, next_y), fill=255, width=round(2 * radius))
            draw.circle((next_x, next_y), radius, fill=255)
            x, y = next_x, next_y
    return mask


def damage(
    photo: Image.Image, mask: Image.Image, kind: str, luck: random.Random
) -> Image.Image:
    """Draws something like the damage of a bad splat inside the mask."""
    side = photo.width
    broken = photo.copy()
    draw = ImageDraw.Draw(broken, "RGBA")

    def place() -> tuple[int, int]:
        return luck.randrange(side), luck.randrange(side)

    if kind == "floaters":
        for _ in range(120):
            colour = (*photo.getpixel(place()), luck.randrange(120, 230))
            draw.circle(place(), luck.uniform(0.01, 0.07) * side, fill=colour)
        broken = broken.filter(ImageFilter.GaussianBlur(3))
    elif kind == "needles":
        for _ in range(700):
            (x, y), turn = place(), luck.uniform(0, math.pi)
            length = luck.uniform(0.05, 0.25) * side
            end = (x + length * math.cos(turn), y + length * math.sin(turn))
            colour = (*photo.getpixel(place()), 220)
            draw.line((x, y, *end), fill=colour, width=luck.randrange(1, 5))
    elif kind == "blur":
        broken = photo.filter(ImageFilter.GaussianBlur(9))
    elif kind == "ghosts":
        broken = Image.blend(photo, ImageChops.offset(photo, 22, 9), 0.5)
    elif kind == "holes":
        for _ in range(130):
            draw.circle(place(), luck.uniform(0.01, 0.05) * side, fill=GREEN)
    return Image.composite(broken, photo, mask)


def make_pairs(scene: Path, number: int) -> list[Pair]:
    """Makes one pair for each job from one BlendedMVS place."""
    luck = random.Random(f"{number} {scene.name}")
    view, others = choose_views(scene, luck)
    moves = sorted(
        ((move(other, view), other.photo) for other in others),
        key=lambda moved: moved[0].share_seen,
        reverse=True,
    )
    (near, near_photo), (second, second_photo) = moves[:2]
    # The user's photo of the hidden areas leaves about a third of the view unseen.
    hidden, hidden_photo = min(moves, key=lambda moved: abs(moved[0].share_seen - 0.7))
    frame = middle(view.photo.size)
    smooth = Image.Resampling.LANCZOS

    def cut(picture: Image.Image, side: int) -> Image.Image:
        return picture.resize((side, side), smooth, box=frame)

    def cut_green(moved: Move, side: int) -> tuple[Image.Image, Image.Image]:
        unseen = moved.unseen.resize((side, side), Image.Resampling.BILINEAR, box=frame)
        unseen = unseen.point(lambda value: 255 * (value > 0))
        picture = cut(moved.photo, side)
        picture.paste(GREEN, mask=unseen)
        return picture, unseen

    small, large = (512, 512), (768, 768)
    broken_mask = paint_mask(512, 0.15, luck)
    hole = paint_mask(768, 0.15, luck)
    kind = DAMAGE[number % len(DAMAGE)]
    seen_from_here, unseen = cut_green(hidden, 768)
    facts = {
        "source": "blendedmvs",
        "scene": scene.name,
        "licence": "CC BY 4.0",
        "split": PLACES[scene.name],
    }
    return [
        Pair(
            job="repair",
            pictures=[
                damage(cut(view.photo, 512), broken_mask, kind, luck),
                near_photo.resize(small, smooth, box=near.closest_crop),
                cut_green(near, 512)[0],
                second_photo.resize(small, smooth, box=second.closest_crop),
            ],
            mask=broken_mask,
            target=cut(view.photo, 512),
            damage=kind,
            **facts,
        ),
        Pair(
            job="inpainting",
            pictures=[
                cut(view.photo, 768),
                near_photo.resize(large, smooth, box=near.closest_crop),
            ],
            mask=hole,
            target=cut(view.photo, 768),
            damage="hole",
            **facts,
        ),
        Pair(
            job="hidden_areas",
            pictures=[
                seen_from_here,
                hidden_photo.resize(large, smooth, box=hidden.closest_crop),
            ],
            mask=unseen,
            target=cut(view.photo, 768),
            damage="unseen",
            **facts,
        ),
    ]
