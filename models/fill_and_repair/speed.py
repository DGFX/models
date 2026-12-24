import statistics
import time
from pathlib import Path

import torch

from models.fill_and_repair.infer import FillAndRepair
from models.fill_and_repair.pairs import list_pairs, read_pair


def measure_speed(weights: Path, pairs: Path, usd_per_second: float) -> None:
    """Times the whole call, from the pictures that come in to the one that goes out."""
    started = time.perf_counter()
    model = FillAndRepair(weights)
    print(f"Loading the model took {time.perf_counter() - started:.1f} s.")

    in_steps = []

    def start(*_: object) -> None:
        torch.cuda.synchronize()
        in_steps.append(-time.perf_counter())

    def stop(*_: object) -> None:
        torch.cuda.synchronize()
        in_steps[-1] += time.perf_counter()

    model.pipe.transformer.register_forward_pre_hook(start)
    model.pipe.transformer.register_forward_hook(stop)

    def time_calls(job: str, size: int, description: str | None = None) -> str:
        pair = next(read_pair(*p) for p in list_pairs(pairs) if p[1]["job"] == job)
        pictures = [
            picture and picture.resize((size, size)) for picture in pair.pictures
        ]
        mask = pair.mask.resize((size, size))
        model(job, pictures, mask, 0, description)
        in_steps.clear()
        torch.cuda.reset_peak_memory_stats()
        seconds = []
        for seed in range(1, 6):
            started = time.perf_counter()
            model(job, pictures, mask, seed, description)
            seconds.append(time.perf_counter() - started)
        usual = statistics.median(seconds)
        return (
            f"| {len(pictures) + (job == 'repair')} | {size} | {usual:.2f} | "
            f"{max(seconds):.2f} | {sum(in_steps) / 5:.2f} | "
            f"{torch.cuda.max_memory_allocated() / 1e9:.1f} | "
            f"{torch.cuda.max_memory_reserved() / 1e9:.1f} | "
            f"{usual * usd_per_second:.5f} |"
        )

    print(
        f"{torch.cuda.get_device_name()}, median of five calls\n\n"
        "| Pictures | Size (px) | Seconds | Slowest | In the four steps | "
        "Memory used (GB) | Memory held (GB) | USD per picture |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    for size in (512, 768):
        for job in ("inpainting", "repair"):
            print(time_calls(job, size), flush=True)
    print("\nThe same with a description, so the text encoder stays on the card too:\n")
    print(time_calls("inpainting", 512, "worn oak floor"), flush=True)
