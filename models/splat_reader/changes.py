import math
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.chance import between, chance
from models.splat_reader.damage import add_damage, rows_where
from models.splat_reader.inputs import (
    Splats,
    neighbour_distance,
    scene_knots,
    scene_unit,
    turned_axes,
)
from models.splat_reader.labels import Crop, crop_in_units, turn_crop
from models.splat_reader.store import Piece


def rounded(values: Tensor, coarsest: float, already_rounded: bool) -> Tensor:
    step = coarsest * between(0.01, 1)
    if already_rounded:
        return values + step * (torch.rand_like(values) - 0.5)
    return (values / step).round() * step


def round_numbers(splats: Splats, already_rounded: bool) -> Splats:
    opacity = rounded(splats.opacity, 1 / 255, already_rounded)
    return replace(
        splats,
        log_size=rounded(splats.log_size, 1 / 16, already_rounded),
        long_axis=F.normalize(rounded(splats.long_axis, 1 / 64, already_rounded)),
        short_axis=F.normalize(rounded(splats.short_axis, 1 / 64, already_rounded)),
        opacity_logit=opacity.clamp(0, 1).logit(),
        colour=rounded(splats.colour, 2 / 255, already_rounded),
    )


def move_inside_shape(splats: Splats, strength: float) -> Splats:
    middle_axis = torch.linalg.cross(splats.short_axis, splats.long_axis)
    axes = torch.stack([splats.long_axis, middle_axis, splats.short_axis], 1)
    steps = strength * torch.randn_like(splats.log_size) * splats.log_size.exp()
    return replace(splats, position=splats.position + (steps[:, None] @ axes)[:, 0])


def poorer_colours(splats: Splats) -> Splats:
    draw = between(0, 1)
    if draw < 0.4:
        degrees = 0 if draw < 0.2 else 1 if draw < 0.3 else 2
        kept = torch.arange(3, device=splats.shine.device) < degrees
        splats = replace(splats, shine=splats.shine * kept)
    if chance(0.1):
        splats = replace(splats, colour=torch.full_like(splats.colour, 0.5))
    return splats


def rotation(w: float, x: float, y: float, z: float) -> Tensor:
    return turned_axes(torch.tensor([w, x, y, z])).mT


def random_turn(up: np.ndarray) -> Tensor:
    mirror = torch.diag(torch.tensor([-1.0 if chance(0.5) else 1.0, 1, 1]))
    if chance(0.5):
        return turned_axes(torch.randn(4)).mT @ mirror
    x, y, z = up.tolist()
    upright = rotation(1 + z, y + 1e-6, -x, 0)
    spin = between(0, math.pi)
    lean, towards = between(0, math.radians(10)) / 2, between(0, 2 * math.pi)
    tilt = rotation(
        math.cos(lean),
        math.sin(lean) * math.cos(towards),
        math.sin(lean) * math.sin(towards),
        0,
    )
    return tilt @ rotation(math.cos(spin), 0, 0, math.sin(spin)) @ mirror @ upright


def damage_crop(crop: Crop, piece: Piece, cameras: Tensor) -> tuple[Crop, float]:
    radius, core_radius = piece.radius / piece.unit, piece.core_radius / piece.unit
    return add_damage(crop, cameras, radius, core_radius), 0.0


def change_crop(crop: Crop, piece: Piece, cameras: Tensor) -> tuple[Crop, float]:
    if chance(0.3):
        splats = round_numbers(crop.splats, piece.already_rounded)
        crop = replace(crop, splats=splats)
    if chance(0.5):
        crop, _ = damage_crop(crop, piece, cameras)
    growth = math.log(between(1, 1.5)) if chance(0.5) else 0.0
    splats = poorer_colours(move_inside_shape(crop.splats, between(0, 0.5)))
    splats = replace(splats, log_size=splats.log_size + growth)
    turn = random_turn(piece.up).to(cameras.device)
    return turn_crop(replace(crop, splats=splats), turn), growth


def join_pieces(left: Crop, right: Crop) -> tuple[Crop, Crop]:
    stretch = 2 ** between(-0.5, 0.5)
    left, right = crop_in_units(left, stretch), crop_in_units(right, 1 / stretch)
    towards = torch.randn(3, device=left.core.device)
    left_side = left.splats.position @ towards > 0
    right_side = right.splats.position @ towards > 0
    return (
        Crop.join([left[rows_where(left_side)], right[rows_where(~right_side)]]),
        Crop.join([right[rows_where(right_side)], left[rows_where(~left_side)]]),
    )


def cut_background(crop: Crop) -> Crop:
    nearest = crop.splats.position.norm(dim=1).argsort()
    return crop[nearest[: int(between(0.25, 0.8) * len(nearest))]]


def change_light(crop: Crop) -> Crop:
    splats, brightness = crop.splats, math.exp(between(-0.4, 0.4))
    tint = brightness * (0.3 * torch.rand(3, device=crop.core.device) - 0.15).exp()
    shine = (splats.shine.expm1() * brightness**2).log1p()
    return replace(
        crop, splats=replace(splats, colour=splats.colour * tint, shine=shine)
    )


def as_new_scene(crop: Crop) -> tuple[Crop, Tensor]:
    position = crop.splats.position
    alone = torch.zeros(len(position), dtype=torch.long, device=position.device)
    distance = neighbour_distance(position, alone)
    crop = crop_in_units(crop, scene_unit(distance, crop.splats.opacity))
    return crop, scene_knots(crop.splats.shape)


def edit_crops(crops: list[Crop], knots: Tensor, share: float) -> None:
    edited = set()
    for left in range(0, len(crops) - 1, 2):
        if chance(share / 3):
            crops[left : left + 2] = join_pieces(*crops[left : left + 2])
            edited |= {left, left + 1}
    for number in range(len(crops)):
        if chance(share / 3):
            crops[number] = cut_background(crops[number])
            edited.add(number)
        if chance(share / 3):
            crops[number] = change_light(crops[number])
    for number in edited:
        crops[number], knots[number] = as_new_scene(crops[number])
