from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from models.splat_reader.inputs import Rows, Scene
from models.splat_reader.labels import Truth
from models.splat_reader.stand_ins import ring_of_cameras, stand_in_truth
from models.splat_reader.store import (
    COLUMNS,
    PARTS,
    RECORD,
    RECORDS_FILE,
    StoredScene,
    boxes,
    decode,
    encode,
    positions,
    write_scene,
)
from shared.checks import Checks

SCENES = 160
OLD_BYTES = 4 * 76


def check_numbers(scene: Scene, truth: Truth, checks: Checks) -> None:
    raw = encode(scene.splats, truth).view(np.uint8).reshape(-1, RECORD.itemsize)
    pairs: list[tuple[Rows, Rows]] = list(
        zip((scene.splats, truth), decode(torch.from_numpy(raw)), strict=True)
    )
    for before, after in pairs:
        for part in fields(before):
            old, new = getattr(before, part.name), getattr(after, part.name)
            error = float((old.float() - new.float()).abs().max())
            checks.expect(error < 0.02, f"stored {part.name}: at most {error:.1e} away")


def check_crops(stored: StoredScene, checks: Checks) -> None:
    everything = stored.read_blocks(np.arange(len(stored.block_parts)))
    part = np.repeat(stored.block_parts, np.diff(stored.starts))
    for seed, (parts, count) in enumerate(((10, 100_000), (2, 200_000), (4, 800_000))):
        crop, piece = stored.read_crop(np.random.default_rng(seed), parts, count)
        chosen = np.random.default_rng(seed).permutation(PARTS)[:parts]
        rows = everything[np.isin(part, chosen)]
        gap = np.linalg.norm(positions(rows) - piece.centre, axis=1)
        nearest = rows[gap.argsort(kind="stable")[: len(crop)]]
        same = np.array_equal(
            np.sort(crop.view(f"V{RECORD.itemsize}"), axis=0),
            np.sort(nearest.view(f"V{RECORD.itemsize}"), axis=0),
        )
        checks.expect(
            same and len(crop) == min(count, len(rows)),
            f"crop of {len(crop):,} from {parts} tenths: exactly the nearest splats "
            f"among all {len(rows):,}",
        )


def store_scene(scene: Scene, folder: Path, checks: Checks) -> None:
    torch.manual_seed(9)
    cameras, up = ring_of_cameras(scene.splats)
    truth = stand_in_truth(scene.splats, cameras)
    check_numbers(scene, truth, checks)
    write_scene(folder, scene, truth, up, cameras, already_rounded=False)
    stored = StoredScene.open(folder)
    print("unit after thinning to 1 to 10 tenths", stored.units.round(3).tolist())
    check_crops(stored, checks)
    size = RECORD.itemsize * len(stored) * SCENES / 1e9
    print(
        f"{RECORD.itemsize} bytes per splat with all numbers of the splat, {SCENES} "
        f"scenes like this one need {size:.0f} GB, the labels alone in 32 bits "
        f"{OLD_BYTES * len(stored) * SCENES / 1e9:.0f} GB"
    )


def make_up_scenes(source: Path, target: Path, numbers: list[int]) -> int:
    scene = StoredScene.open(source)
    real = scene.read_blocks(np.arange(len(scene.block_parts)))
    for number in numbers:
        chance = np.random.default_rng(number)
        records = real.copy()
        table = records.view(RECORD)[:, 0]
        turn = np.linalg.qr(chance.normal(size=(3, 3)))[0].astype(np.float32)
        table["position"] = table["position"] @ turn
        for name in ("importance", "normal", "directions"):
            whole = np.iinfo(COLUMNS[name][0])
            table[name] = chance.integers(
                0, whole.max, table[name].shape, whole.dtype, endpoint=True
            )
        table["amount"] = 2 * chance.random(table["amount"].shape, np.float32)
        table["distance"] = 5 * chance.random(table["distance"].shape, np.float32)
        table["known"] = chance.integers(0, 128, table["known"].shape)
        folder = target / f"{number:03}"
        folder.mkdir(parents=True, exist_ok=True)
        records.tofile(folder / RECORDS_FILE)
        low, high = boxes(table["position"], scene.starts[:-1])
        replace(
            scene, folder=folder, low=low, high=high, cameras=scene.cameras @ turn
        ).save()
    return 0
