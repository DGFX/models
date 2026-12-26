import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from models.splat_reader.changes import change_crop, edit_crops
from models.splat_reader.grid import Neighbours, Stage, neighbour_table
from models.splat_reader.inputs import neighbour_distance, prepare
from models.splat_reader.labels import Crop, Truth, crop_in_units
from models.splat_reader.network import Settings
from models.splat_reader.store import Batch, Piece, decode

type ChangeCrop = Callable[[Crop, Piece, Tensor], tuple[Crop, float]]

EDITED = 0.2


@dataclass(frozen=True)
class Example:
    numbers: Tensor
    stages: tuple[Stage, ...]
    truth: Truth
    crops: Tensor
    core: Tensor


def make_example(
    batch: Batch,
    settings: Settings,
    device: str,
    change: ChangeCrop = change_crop,
    edited: float = EDITED,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours] = neighbour_table,
) -> Example:
    splats, truth = decode(batch.records.to(device, non_blocking=True))
    centres, cameras, knots = (
        torch.from_numpy(np.stack(arrays)).to(device)
        for arrays in zip(
            *((piece.centre, piece.cameras, piece.knots) for piece in batch.pieces),
            strict=True,
        )
    )
    crops, begin = [], 0
    for number, piece in enumerate(batch.pieces):
        rows = slice(begin, begin + piece.count)
        begin += piece.count
        own = replace(splats[rows], position=splats.position[rows] - centres[number])
        core = own.position.norm(dim=1) <= piece.core_radius
        crop = crop_in_units(Crop(own, truth[rows], core), piece.unit)
        near = (cameras[number] - centres[number]) / piece.unit
        crop, growth = change(crop, piece, near)
        knots[number, 1] += 3 * (growth - math.log(piece.unit))
        crops.append(crop)
    edit_crops(crops, knots, edited)
    counts = torch.tensor([len(crop) for crop in crops], device=device)
    owner = torch.arange(len(crops), device=device).repeat_interleave(counts)
    everything = Crop.join(crops)
    distance = neighbour_distance(everything.splats.position, owner)
    numbers, stages = prepare(
        everything.splats, owner, distance, knots, settings, find_neighbours
    )
    return Example(numbers, stages, everything.truth, owner, everything.core)
