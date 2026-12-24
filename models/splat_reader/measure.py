import gc
import math
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

from models.splat_reader.check_inputs import SplatArrays
from models.splat_reader.examples import make_example
from models.splat_reader.grid import Neighbours, neighbour_table
from models.splat_reader.infer import answer_splats
from models.splat_reader.inputs import ANSWERED, neighbour_distance
from models.splat_reader.network import READER, SplatReader
from models.splat_reader.store import (
    CROPS_PER_STEP,
    SHARE_OF_STEPS,
    Batch,
    BatchReader,
    decode,
)
from models.splat_reader.train import Recipe, Training

WARM_UP = 5
STEPS = WARM_UP + 30
READ_BATCHES = 40
RUNS = {"pilot": 5_000, "3 x 3,000": 9_000, "full": 25_000}
FILE_SIZES = (1_000_000, 3_000_000, 8_000_000)


def finished() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def clear_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_gib() -> tuple[float, float]:
    used, held = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    return used / 2**30, held / 2**30


def convolutions() -> dict[str, Callable[[Tensor, Tensor], Neighbours]]:
    from models.splat_reader.with_spconv import spconv_table

    return {"plain": neighbour_table, "spconv": spconv_table}


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def time_reading(folders: list[Path], threads: int) -> None:
    reader = BatchReader(folders, seed=13, threads=threads)
    for title in ("for the first time", "again"):
        began = time.perf_counter()
        for _ in reader.pool.map(reader.read, range(READ_BATCHES)):
            pass
        seconds = (time.perf_counter() - began) / READ_BATCHES
        print(f"{threads} threads read a batch {title} in {seconds:.3f} s", flush=True)


def time_neighbour_search(batch: Batch) -> float:
    splats, _ = decode(batch.records.cuda())
    counts = torch.tensor([piece.count for piece in batch.pieces])
    crops = torch.arange(len(counts)).repeat_interleave(counts).cuda()
    times = []
    for _ in range(5):
        began = finished()
        neighbour_distance(splats.position, crops)
        times.append(finished() - began)
    return min(times)


def time_steps(
    training: Training,
    batch_of: Callable[[int], Batch],
    steps: range,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours],
) -> list[float]:
    seconds = []
    for step in steps:
        torch.manual_seed(step)
        began = finished()
        training.learn(
            make_example(
                batch_of(step), READER, "cuda", find_neighbours=find_neighbours
            )
        )
        seconds.append(finished() - began)
    return seconds[WARM_UP:]


def measure_convolution(
    name: str, reader: BatchReader, steps: range, searching: float, hourly_usd: float
) -> str:
    clear_memory()
    training = Training(READER, Recipe(1000), "cuda", torch.float16)
    find_neighbours = convolutions()[name]
    from_volume = time_steps(training, reader, steps, find_neighbours)
    used, held = peak_gib()
    batches = dict(zip(steps, reader.pool.map(reader.read, steps), strict=True))
    from_memory = time_steps(training, batches.__getitem__, steps, find_neighbours)
    is_whole = [len(batches[step].pieces) == 1 for step in steps[WARM_UP:]]
    pairs = list(zip(from_memory, is_whole, strict=True))
    crops = mean([seconds for seconds, whole in pairs if not whole])
    scene = mean([seconds for seconds, whole in pairs if whole])
    share = SHARE_OF_STEPS[CROPS_PER_STEP.index(1)]
    usual = (1 - share) * crops + share * scene
    waiting = 1 - sum(from_memory) / sum(from_volume)
    prices = [count * usual / 3600 * hourly_usd for count in RUNS.values()]
    return (
        f"| {name} | {crops:.3f} | {scene:.3f} | {usual:.3f} | {waiting:.1%} "
        f"| {used:.1f}, {held:.1f} | {searching * 1000:.0f} ms, "
        f"{searching / usual:.1%} | " + " | ".join(f"{usd:.2f}" for usd in prices)
    ) + " |"


def measure_training(folders: list[Path], threads: int, hourly_usd: float) -> None:
    time_reading(folders, threads)
    reader = BatchReader(folders, seed=12, threads=threads)
    searching = time_neighbour_search(reader.read(0))
    print(
        "| Convolution | Step of crops, s | Step of a whole scene, s | Usual step, s "
        "| GPU waits for data | Memory used, held, GiB | 8th neighbour | "
        + " | ".join(f"{name}, USD" for name in RUNS)
        + " |"
    )
    for number, name in enumerate(convolutions()):
        steps = range(number * STEPS, (number + 1) * STEPS)
        row = measure_convolution(name, reader, steps, searching, hourly_usd)
        print(row, flush=True)


def file_of(splats: SplatArrays, count: int) -> SplatArrays:
    middle = splats.position.median(0).values
    nearest = (splats.position - middle).norm(dim=1).argsort()[:count]
    width = 2 * (splats.position[nearest] - middle).abs().max()
    parts = []
    for copy in range(math.ceil(count / len(nearest))):
        shift = torch.tensor([copy * float(width), 0, 0])
        part = splats[nearest]
        parts.append(replace(part, position=part.position + shift))
    return SplatArrays.join(parts)[:count]


def measure_answers(splats: SplatArrays, hourly_usd: float) -> None:
    model = SplatReader(READER).cuda().eval()
    print("| Splats | Convolution | Seconds | Memory used, held, GiB | USD |")
    print("|---|---|---|---|---|")
    for count in FILE_SIZES:
        file = file_of(splats, count)
        for name, find_neighbours in convolutions().items():
            seconds = []
            for _ in range(2):
                clear_memory()
                begin = finished()
                answers, states = answer_splats(
                    model,
                    READER,
                    file.position.cuda(),
                    file.log_size.cuda(),
                    file.rotation.cuda(),
                    file.opacity.cuda(),
                    file.harmonics.cuda(),
                    find_neighbours=find_neighbours,
                )
                seconds.append(finished() - begin)
            answered = states.cpu() == ANSWERED
            if not torch.equal(answers["seen"].isfinite().all(1), answered):
                raise AssertionError(f"{name}: splats without an answer")
            used, held = peak_gib()
            print(
                f"| {count:,} | {name} | {min(seconds):.2f} | {used:.1f}, {held:.1f} "
                f"| {min(seconds) / 3600 * hourly_usd:.5f} |",
                flush=True,
            )
