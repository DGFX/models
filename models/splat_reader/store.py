import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.grid import LARGEST_CELL, hilbert_code
from models.splat_reader.inputs import (
    Scene,
    Splats,
    neighbour_distance,
    scene_unit,
)
from models.splat_reader.labels import DIRECTIONS, KINDS, KNOWN, Truth
from shared.locked_scenes import refuse_test_scenes

RECORDS_FILE = "splats.bin"
INDEX_FILE = "index.npz"
PARTS = 10
BLOCK_ROWS = 256
CAMERAS = 16
CORE_SHARE = 0.9
FULL_16_BITS = 2**15 - 1
FULL_8_BITS = 2**7 - 1
CROPS_PER_STEP = (8, 4, 1)
SHARE_OF_STEPS = (0.5, 0.3, 0.2)
FIRST_SCENES = 4
STEPS_PER_NEW_SCENE = 3
COLUMNS = {
    "position": ("<f4", 3),
    "log_size": ("<f2", 3),
    "long_axis": ("<i2", 3),
    "short_axis": ("<i2", 3),
    "opacity_logit": ("<f2", 1),
    "colour": ("<f2", 3),
    "shine": ("<f2", 3),
    "amount": ("<f2", 1),
    "distance": ("<f2", 1),
    "importance": ("<i2", 3),
    "normal": ("<i1", 3),
    "broken": ("<u1", 1),
    "known": ("<u1", 1),
    "directions": ("<u1", DIRECTIONS),
}
RECORD = np.dtype([(name, kind, (width,)) for name, (kind, width) in COLUMNS.items()])
TORCH_KINDS = {
    "<f4": torch.float32,
    "<f2": torch.float16,
    "<i2": torch.int16,
    "<i1": torch.int8,
    "<u1": torch.uint8,
}


@dataclass(frozen=True)
class Piece:
    count: int
    centre: np.ndarray
    radius: float
    core_radius: float
    unit: float
    up: np.ndarray
    cameras: np.ndarray
    knots: np.ndarray
    already_rounded: bool


@dataclass(frozen=True)
class Batch:
    records: Tensor
    pieces: list[Piece]


def pack_bits(flags: Tensor) -> Tensor:
    return (flags.byte() << torch.arange(flags.shape[1], device=flags.device)).sum(1)


def unpack_bits(bits: Tensor, count: int) -> Tensor:
    return (bits >> torch.arange(count, device=bits.device) & 1).bool()


def encode(splats: Splats, truth: Truth) -> np.ndarray:
    largest = truth.directions.amax(1, keepdim=True).clamp(min=1e-12)
    columns = {
        "position": splats.position,
        "log_size": splats.log_size,
        "long_axis": (FULL_16_BITS * splats.long_axis).round(),
        "short_axis": (FULL_16_BITS * splats.short_axis).round(),
        "opacity_logit": splats.opacity_logit,
        "colour": splats.colour,
        "shine": splats.shine,
        "amount": truth.amount,
        "distance": truth.distance,
        "importance": (FULL_16_BITS * truth.importance).round(),
        "normal": (FULL_8_BITS * truth.normal).round(),
        "broken": pack_bits(truth.broken),
        "known": pack_bits(truth.known),
        "directions": (255 * truth.directions / largest).round(),
    }
    records = np.empty(len(splats), RECORD)
    for name, values in columns.items():
        records[name] = values.view(len(splats), -1).cpu().numpy()
    return records


def decode(records: Tensor) -> tuple[Splats, Truth]:
    sizes = [RECORD[name].itemsize for name in COLUMNS]
    column = {
        name: part.contiguous().view(TORCH_KINDS[kind])
        for (name, (kind, _)), part in zip(
            COLUMNS.items(), records.split(sizes, dim=1), strict=True
        )
    }
    directions = column["directions"].float()
    splats = Splats(
        column["position"],
        column["log_size"].float(),
        column["long_axis"] / FULL_16_BITS,
        column["short_axis"] / FULL_16_BITS,
        column["opacity_logit"][:, 0].float(),
        column["colour"].float(),
        column["shine"].float(),
    )
    truth = Truth(
        column["amount"][:, 0].float(),
        column["distance"][:, 0].float(),
        directions / directions.sum(1, keepdim=True).clamp(min=1),
        column["importance"] / FULL_16_BITS,
        F.normalize(column["normal"].float(), dim=1),
        unpack_bits(column["broken"], len(KINDS)),
        unpack_bits(column["known"], KNOWN),
    )
    return splats, truth


def write_scene(
    folder: Path,
    scene: Scene,
    truth: Truth,
    up: Tensor,
    cameras: Tensor,
    already_rounded: bool,
) -> None:
    position = scene.splats.position
    part = torch.randperm(len(position), device=position.device) % PARTS
    cells = (position - position.amin(0)).long().clamp(max=LARGEST_CELL)
    bits = LARGEST_CELL.bit_length()
    order = (part << 3 * bits | hilbert_code(cells, bits)).argsort()
    records = encode(scene.splats[order], truth[order])
    part, opacity = part[order], scene.splats.opacity[order]
    units = []
    for count in range(1, PARTS + 1):
        own = part < count
        distance = neighbour_distance(position[order][own], torch.zeros_like(part[own]))
        units.append(scene_unit(distance, opacity[own]))
    folder.mkdir(parents=True, exist_ok=True)
    records.tofile(folder / RECORDS_FILE)
    StoredScene(
        folder,
        *index_blocks(records["position"], part.cpu().numpy()),
        units=np.array(units),
        knots=scene.knots.cpu().numpy(),
        up=up.cpu().numpy(),
        cameras=cameras.cpu().numpy(),
        already_rounded=np.array(already_rounded),
    ).save()


def index_blocks(position: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, ...]:
    counts = np.bincount(part, minlength=PARTS)
    begins = counts.cumsum() - counts
    starts = np.concatenate(
        [
            np.arange(begin, begin + count, BLOCK_ROWS)
            for begin, count in zip(begins, counts, strict=True)
        ]
    )
    return np.append(starts, len(position)), part[starts], *boxes(position, starts)


def boxes(position: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.minimum.reduceat(position, starts), np.maximum.reduceat(position, starts)


@dataclass(frozen=True)
class StoredScene:
    folder: Path
    starts: np.ndarray
    block_parts: np.ndarray
    low: np.ndarray
    high: np.ndarray
    units: np.ndarray
    knots: np.ndarray
    up: np.ndarray
    cameras: np.ndarray
    already_rounded: np.ndarray

    @classmethod
    def open(cls, folder: Path) -> Self:
        refuse_test_scenes(folder, folder.name)
        with np.load(folder / INDEX_FILE) as arrays:
            return cls(folder, *(arrays[part.name] for part in fields(cls)[1:]))

    def save(self) -> None:
        arrays = {part.name: getattr(self, part.name) for part in fields(self)[1:]}
        np.savez(self.folder / INDEX_FILE, **arrays)

    def __len__(self) -> int:
        return int(self.starts[-1])

    def read_blocks(self, blocks: np.ndarray) -> np.ndarray:
        begins, ends = self.starts[blocks], self.starts[blocks + 1]
        breaks = np.flatnonzero(begins[1:] != ends[:-1])
        begins, ends = begins[np.append(0, breaks + 1)], ends[np.append(breaks, -1)]
        rows, row = int((ends - begins).sum()), 0
        records = np.empty((rows, RECORD.itemsize), np.uint8)
        with (self.folder / RECORDS_FILE).open("rb", buffering=0) as file:
            for begin, end in zip(begins.tolist(), ends.tolist(), strict=True):
                target = records[row : row + end - begin]
                place = begin * RECORD.itemsize
                if os.preadv(file.fileno(), [target], place) != target.size:
                    raise EOFError(f"{self.folder} ends too early")
                row += end - begin
        return records

    def read_crop(
        self, chance: np.random.Generator, parts: int, count: int
    ) -> tuple[np.ndarray, Piece]:
        chosen = chance.permutation(PARTS)[:parts]
        blocks = np.flatnonzero(np.isin(self.block_parts, chosen))
        rows = np.diff(self.starts)[blocks]
        centre, radius, core_radius = np.zeros(3, np.float32), math.inf, math.inf
        if rows.sum() <= count:
            records = self.read_blocks(blocks)
        else:
            block = chance.choice(blocks, 1, p=rows / rows.sum())
            centre = chance.choice(positions(self.read_blocks(block)))
            low, high = self.low[blocks] - centre, self.high[blocks] - centre
            nearest = np.linalg.norm(np.maximum(np.maximum(low, -high), 0), axis=1)
            farthest = np.linalg.norm(np.maximum(-low, high), axis=1)
            order = farthest.argsort()
            enough = np.searchsorted(rows[order].cumsum(), count)
            records = self.read_blocks(blocks[nearest <= farthest[order[enough]]])
            gap = np.linalg.norm(positions(records) - centre, axis=1)
            edges = (round(CORE_SHARE * count) - 1, count - 1)
            kept = np.argpartition(gap, edges)[:count]
            core_radius, radius = gap[kept[list(edges)]].tolist()
            records = records.take(kept, axis=0)
        piece = Piece(
            len(records),
            centre,
            radius,
            core_radius,
            float(self.units[parts - 1]),
            self.up,
            chance.choice(self.cameras, CAMERAS),
            self.knots,
            bool(self.already_rounded),
        )
        return records, piece


def positions(records: np.ndarray) -> np.ndarray:
    return records.view(RECORD)["position"][:, 0]


def join_crops(found: list[tuple[np.ndarray, Piece]]) -> Batch:
    records = torch.empty(
        (sum(piece.count for _, piece in found), RECORD.itemsize),
        dtype=torch.uint8,
        pin_memory=torch.cuda.is_available(),
    )
    np.concatenate([crop for crop, _ in found], out=records.numpy())
    return Batch(records, [piece for _, piece in found])


class BatchReader:
    def __init__(
        self,
        folders: list[Path],
        seed: int,
        splats: int = 800_000,
        threads: int = 8,
        ahead: int = 16,
    ) -> None:
        refuse_test_scenes(*folders, *(folder.name for folder in folders))
        order = np.random.default_rng(seed).permutation(len(folders))
        self.folders = [folders[place] for place in order]
        self.open = cache(StoredScene.open)
        self.pool = ThreadPoolExecutor(threads)
        self.seed = seed
        self.splats = splats
        self.ahead = ahead
        self.coming: dict[int, Future[Batch]] = {}

    def __call__(self, step: int) -> Batch:
        for later in range(step, step + self.ahead):
            if later not in self.coming:
                self.coming[later] = self.pool.submit(self.read, later)
        return self.coming.pop(step).result()

    def read(self, step: int) -> Batch:
        chance = np.random.default_rng((self.seed, step))
        crops = int(chance.choice(CROPS_PER_STEP, p=SHARE_OF_STEPS))
        count = self.splats // crops
        joined = min(len(self.folders), FIRST_SCENES + step // STEPS_PER_NEW_SCENE)
        found = []
        for number in chance.integers(joined, size=crops):
            scene = self.open(self.folders[number])
            parts = PARTS * count / len(scene)
            least = 1 if crops == 1 else min(PARTS, math.ceil(parts))
            most = max(1, min(PARTS, math.floor(parts))) if crops == 1 else PARTS
            kept = int(chance.integers(least, most, endpoint=True))
            found.append(scene.read_crop(chance, kept, count))
        return join_crops(found)
