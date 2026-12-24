import gc
import math
import time
from collections.abc import Callable, Sequence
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
    FIRST_SCENES,
    SHARE_OF_STEPS,
    STEPS_PER_NEW_SCENE,
    Batch,
    BatchReader,
    decode,
)
from models.splat_reader.train import Recipe, Training
from shared.checks import Checks

WARM_UP = 5
STEPS = WARM_UP + 30
LONG_RUN = 60
STEPS_PER_LINE = 20
MOST_WAITING = 0.05
RUNS = {"pilot": 5_000, "3 x 3,000": 9_000, "full": 25_000}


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
    find_neighbours: Callable[[Tensor, Tensor], Neighbours] = neighbour_table,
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
    return seconds


def measure_convolution(
    name: str, batches: list[Batch], searching: float, hourly_usd: float
) -> str:
    clear_memory()
    training = Training(READER, Recipe(1000), "cuda", torch.float16)
    seconds = time_steps(
        training, batches.__getitem__, range(STEPS), convolutions()[name]
    )
    used, held = peak_gib()
    crops, scene = (
        mean(
            [
                took
                for took, batch in zip(
                    seconds[WARM_UP:], batches[WARM_UP:], strict=True
                )
                if (len(batch.pieces) == 1) == is_whole
            ]
        )
        for is_whole in (False, True)
    )
    share = SHARE_OF_STEPS[CROPS_PER_STEP.index(1)]
    usual = (1 - share) * crops + share * scene
    prices = [count * usual / 3600 * hourly_usd for count in RUNS.values()]
    return (
        f"| {name} | {crops:.3f} | {scene:.3f} | {usual:.3f} "
        f"| {used:.1f}, {held:.1f} | {searching * 1000:.0f} ms, "
        f"{searching / usual:.1%} | " + " | ".join(f"{usd:.2f}" for usd in prices)
    ) + " |"


def measure_training(folders: list[Path], hourly_usd: float) -> None:
    reader = BatchReader(folders, seed=12)
    batches = list(reader.pool.map(reader.read, range(STEPS)))
    searching = time_neighbour_search(batches[0])
    print(
        "| Convolution | Step of crops, s | Step of a whole scene, s | Usual step, s "
        "| Memory used, held, GiB | 8th neighbour | "
        + " | ".join(f"{name}, USD" for name in RUNS)
        + " |"
    )
    for name in convolutions():
        print(measure_convolution(name, batches, searching, hourly_usd), flush=True)


def measure_waiting(folders: list[Path], checks: Checks) -> None:
    training = Training(READER, Recipe(LONG_RUN), "cuda", torch.float16)
    reader = BatchReader(folders, seed=14)
    waited, seconds = [], []

    def next_batch(step: int) -> Batch:
        asked = time.perf_counter()
        batch = reader(step)
        waited.append(time.perf_counter() - asked)
        return batch

    for first in range(0, LONG_RUN, STEPS_PER_LINE):
        steps = range(first, first + STEPS_PER_LINE)
        block = time_steps(training, next_batch, steps)
        seconds += block
        print(
            f"steps {first} to {steps[-1]}: {mean(block):.3f} s per step, "
            f"{mean(waited[first:]):.3f} s of them without data, "
            f"the longest step {max(block):.1f} s",
            flush=True,
        )
    last = range(LONG_RUN - STEPS_PER_LINE, LONG_RUN)
    read_again = time_steps(training, reader, last)
    batches = dict(zip(last, reader.pool.map(reader.read, last), strict=True))
    from_memory = time_steps(training, batches.__getitem__, last)
    joining, joined, ideal = (
        mean(times[WARM_UP:])
        for times in (seconds[-STEPS_PER_LINE:], read_again, from_memory)
    )
    print(
        f"steps {last[WARM_UP]} to {last[-1]}: {joining:.3f} s per step while new "
        f"scenes join, {joined:.3f} s when the same data is read again, {ideal:.3f} s "
        "with batches from memory"
    )
    all_joined = STEPS_PER_NEW_SCENE * (len(folders) - FIRST_SCENES)
    for count in (3_000, 5_000, 25_000):
        took = (
            sum(seconds)
            + (all_joined - LONG_RUN) * joining
            + (count - all_joined) * joined
        )
        share = 1 - count * ideal / took
        checks.expect(
            share < MOST_WAITING,
            f"in a run of {count:,} steps the GPU waits {share:.1%} of the time",
        )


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


def time_answers(
    model: SplatReader,
    file: SplatArrays,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours],
) -> float:
    clear_memory()
    began = finished()
    answers, states = answer_splats(
        model, READER, **vars(file.to("cuda")), find_neighbours=find_neighbours
    )
    seconds = finished() - began
    if not torch.equal(answers["seen"].isfinite().all(1), states.cpu() == ANSWERED):
        raise AssertionError("splats without an answer")
    return seconds


def measure_answers(
    splats: SplatArrays, sizes: Sequence[int], hourly_usd: float
) -> None:
    model = SplatReader(READER).cuda().eval()
    print("| Splats | Convolution | Seconds | Memory used, held, GiB | USD |")
    print("|---|---|---|---|---|")
    for count in sizes:
        file = file_of(splats, count)
        for name, find_neighbours in convolutions().items():
            seconds = min(time_answers(model, file, find_neighbours) for _ in range(2))
            used, held = peak_gib()
            print(
                f"| {count:,} | {name} | {seconds:.2f} | {used:.1f}, {held:.1f} "
                f"| {seconds / 3600 * hourly_usd:.5f} |",
                flush=True,
            )
