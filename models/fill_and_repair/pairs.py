import json
import random
import zipfile
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from models.fill_and_repair.jobs import JOBS
from shared.locked_scenes import refuse_test_scenes

GREEN = (0, 255, 0)


@dataclass(frozen=True)
class Pair:
    """One training pair. All its pictures have the same size.

    `pictures` follow the slots of the job in jobs.py without the mask, and a missing
    one is None. `mask` is white where the picture may change. `target` is the right
    answer. `damage` says in one or two words what is wrong with the first picture,
    and "none" when the right answer is to change nothing.
    """

    job: str
    pictures: Sequence[Image.Image | None]
    mask: Image.Image
    target: Image.Image
    source: str
    scene: str
    licence: str
    split: str
    damage: str
    description: str = ""


@dataclass(frozen=True)
class Draw:
    """What one sample of the training is: the stage, the job, the longer side in px."""

    stage: int
    job: str
    size: int


@dataclass(frozen=True)
class Sample:
    """What the model reads for one draw, and the answer it should give."""

    draw: Draw
    slots: list[Image.Image]
    mask: Image.Image
    target: Image.Image
    description: str


def check_pictures(
    job: str, pictures: Sequence[Image.Image | None], mask: Image.Image
) -> None:
    names = [slot for slot in JOBS[job].slots if slot != "mask"]
    if len(pictures) != len(names) or pictures[0] is None:
        raise ValueError(
            f"{job} takes {len(names)} pictures in this order: {', '.join(names)}. "
            "The first one must be there. Give None for another one that is missing."
        )
    width, height = mask.size
    if width % 16 or height % 16 or width * height > 1024 * 1024:
        raise ValueError(
            f"The mask has {width} x {height} px. Both sides must be multiples of 16, "
            "and more than 1024 x 1024 px are not possible."
        )
    for name, picture in zip(names, pictures, strict=True):
        if picture and picture.size != mask.size:
            raise ValueError(f"The {name} is not as large as the mask.")


def fill_slots(
    job: str, pictures: Sequence[Image.Image | None], mask: Image.Image
) -> list[Image.Image]:
    """Builds what the model reads. Training and use both go through here."""
    green = Image.new("RGB", mask.size, GREEN)
    slots = [picture.convert("RGB") if picture else green for picture in pictures]
    if "mask" in JOBS[job].slots:
        slots.insert(JOBS[job].slots.index("mask"), mask.convert("RGB"))
    else:
        slots[0] = Image.composite(green, slots[0], mask)
    return slots


def to_tensor(picture: Image.Image, device: torch.device) -> torch.Tensor:
    values = torch.from_numpy(np.array(picture)).to(device)
    return values.view(1, picture.height, picture.width, -1).permute(0, 3, 1, 2)


def to_picture(values: torch.Tensor) -> Image.Image:
    return Image.fromarray(values[0].round().byte().permute(1, 2, 0).cpu().numpy())


def write_pairs(place: Path, pairs: Iterable[Pair]) -> int:
    """Writes the pairs of one job and one place to `<job>/<source>/<scene>`.

    Each pair is one zip file with `1.png`, `2.png` and so on for `Pair.pictures`,
    `mask.png` and `target.png`. A missing picture has no file. `pairs.jsonl` holds
    one line of facts per pair. It is written last, so a place that is not finished
    is not found.
    """
    place.mkdir(parents=True, exist_ok=True)
    facts_file = place / "pairs.jsonl"
    facts_file.unlink(missing_ok=True)
    lines = []
    for number, pair in enumerate(pairs):
        check_pictures(pair.job, pair.pictures, pair.mask)
        if pair.target.size != pair.mask.size:
            raise ValueError("The target is not as large as the mask.")
        if place.parts[-3:] != (pair.job, pair.source, pair.scene):
            raise ValueError(f"{place} is not the place for {pair.job}/{pair.scene}")
        if pair.split not in ("train", "val", "locked"):
            raise ValueError(f"{pair.split!r} is not train, val or locked")
        name = f"{number:05d}"
        files = {str(slot): p for slot, p in enumerate(pair.pictures, 1) if p}
        files |= {"mask": pair.mask.convert("L"), "target": pair.target}
        with zipfile.ZipFile(place / f"{name}.zip", "w") as archive:
            for file, picture in files.items():
                content = BytesIO()
                picture.save(content, "png")
                archive.writestr(f"{file}.png", content.getvalue())
        facts = {
            "name": name,
            "size": pair.mask.size,
            "job": pair.job,
            "source": pair.source,
            "scene": pair.scene,
            "licence": pair.licence,
            "split": pair.split,
            "damage": pair.damage,
            "description": pair.description,
        }
        lines.append(json.dumps(facts))
    facts_file.write_text("\n".join(lines))
    return len(lines)


def list_pairs(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Reads the facts of all pairs, each with the path of its zip file."""
    places = sorted(root.glob("*/*/*/pairs.jsonl"))
    # On a volume the first look into a file takes a moment, so 32 at the same time.
    with ThreadPoolExecutor(32) as threads:
        texts = list(threads.map(Path.read_text, places))
    return [
        (place.with_name(f"{facts['name']}.zip"), facts)
        for place, text in zip(places, texts, strict=True)
        for facts in map(json.loads, text.splitlines())
    ]


def read_pair(path: Path, facts: dict[str, Any]) -> Pair:
    with zipfile.ZipFile(path) as archive:
        stored = set(archive.namelist())

        def read(name: str) -> Image.Image | None:
            if f"{name}.png" not in stored:
                return None
            picture = Image.open(BytesIO(archive.read(f"{name}.png")))
            picture.load()
            return picture

        count = sum(slot != "mask" for slot in JOBS[facts["job"]].slots)
        pictures = [read(str(slot)) for slot in range(1, count + 1)]
        mask, target = read("mask"), read("target")
    if mask is None or target is None:
        raise ValueError(f"{path} has no mask or no target")
    known = {name: facts[name] for name in Pair.__dataclass_fields__ if name in facts}
    return Pair(pictures=pictures, mask=mask, target=target, **known)


def find_green(picture: Image.Image) -> Image.Image:
    green = (np.asarray(picture) == GREEN).all(axis=-1)
    return Image.fromarray(255 * green.astype(np.uint8))


def shrink(picture: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Makes a picture smaller. What touches pure green or white mask stays that."""
    smooth = Image.Resampling.BILINEAR
    small = picture.resize(size, smooth)
    if picture.mode == "L":
        return small.point(lambda value: 255 * (value > 0))
    small.paste(GREEN, mask=shrink(find_green(picture), size))
    return small


def shrink_pair(pair: Pair, size: int) -> Pair:
    """Makes the longer side of all its pictures `size` px long, but never longer."""
    scale = size / max(pair.mask.size)
    if scale >= 1:
        return pair
    width, height = (16 * round(scale * side / 16) for side in pair.mask.size)
    return replace(
        pair,
        pictures=[p and shrink(p, (width, height)) for p in pair.pictures],
        mask=shrink(pair.mask, (width, height)),
        target=shrink(pair.target, (width, height)),
    )


def choose_colours(luck: random.Random) -> Callable[[Image.Image], Image.Image]:
    """Returns one change of brightness, tint, contrast and saturation for a pair."""
    saturation = luck.uniform(0.5, 1.5)
    grey = (0.299, 0.587, 0.114)
    mix = []
    curves = []
    brightness = luck.uniform(0.75, 1.25)
    contrast = luck.uniform(0.8, 1.25)
    for row in range(3):
        mix += [
            saturation * (row == column) + (1 - saturation) * grey[column]
            for column in range(3)
        ]
        mix.append(0)
        gain = brightness * luck.uniform(0.85, 1.15)
        curves += [
            round(255 * min(1, gain * (value / 255) ** contrast))
            for value in range(256)
        ]

    def recolour(picture: Image.Image) -> Image.Image:
        changed = picture.convert("RGB", mix).point(curves)
        changed.paste(GREEN, mask=find_green(picture))
        return changed

    return recolour


class PairLoader:
    """Reads one training pair per draw and changes it at random.

    The changes depend only on the seed and on the number of the draw, so a run that
    was stopped goes on with the same samples.
    """

    def __init__(self, root: Path, draws: Sequence[Draw], seed: int) -> None:
        self.draws = draws
        self.seed = seed
        by_job = defaultdict(list)
        pairs = list_pairs(root)
        refuse_test_scenes(
            *{facts[k] for _, facts in pairs for k in ("source", "scene")}
        )
        for path, facts in pairs:
            if facts["split"] == "locked":
                raise ValueError(
                    f"{path} holds a locked place. Locked places are for the last "
                    "exam only, take them out of the training pairs."
                )
            if facts["split"] == "train":
                by_job[facts["job"]].append((path, facts))
        missing = {draw.job for draw in draws} - set(by_job)
        if missing:
            raise ValueError(f"{root} has no train pairs for {', '.join(missing)}")

        def shuffle_again_and_again(job: str) -> Iterator[tuple[Path, dict[str, Any]]]:
            luck = random.Random(f"{seed} {job}")
            while True:
                yield from luck.sample(by_job[job], len(by_job[job]))

        order = {job: shuffle_again_and_again(job) for job in by_job}
        self.pairs = [next(order[draw.job]) for draw in draws]

    def load(self, number: int) -> Sample:
        draw = self.draws[number]
        pair = shrink_pair(read_pair(*self.pairs[number]), draw.size)
        luck = random.Random(f"{self.seed} {number}")
        pictures, target = list(pair.pictures), pair.target
        if luck.random() < 0.8:
            recolour = choose_colours(luck)
            pictures = [p and recolour(p) for p in pictures]
            target = recolour(target)
        if draw.job == "repair":
            pictures[2:] = [p if luck.random() < 0.85 else None for p in pictures[2:]]
        return Sample(
            draw,
            fill_slots(draw.job, pictures, pair.mask),
            pair.mask,
            target,
            pair.description if luck.random() < 0.5 else "",
        )

    def load_from(self, start: int) -> Iterator[Sample]:
        """Loads 32 samples ahead, because the first look at a pair can take a second."""
        with ThreadPoolExecutor(16) as threads:
            waiting = deque()
            for number in range(start, len(self.draws)):
                waiting.append(threads.submit(self.load, number))
                if len(waiting) == 32:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
