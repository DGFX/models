import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import modal
import torch

from models.fill_and_repair.jobs import JOBS
from models.fill_and_repair.pairs import Draw, PairLoader
from models.fill_and_repair.train import plan_draws, train


def plan_first_steps() -> list[Draw]:
    """Every kind of sample that the whole run has, 100 of the two most frequent ones."""
    luck = random.Random(0)
    draws = []
    for stage, repairs, small, large in ((1, 100, 100, 20), (2, 20, 0, 20)):
        part = repairs * [Draw(stage, "repair", 512)]
        for job in ("inpainting", "hidden_areas"):
            part += small // 2 * [Draw(stage, job, 512)]
            part += large // 2 * [Draw(stage, job, 768)]
        draws += luck.sample(part, len(part))
    return draws


def measure_first_steps(
    weights: Path,
    pairs: Path,
    run: Path,
    volume: modal.Volume,
    usd_per_second: float,
) -> None:
    """Runs the first steps, prints seconds and memory, and what the whole run costs."""
    draws = plan_first_steps()
    # Every made-up pair once. A second time it would come from the memory.
    new_pairs = [Draw(1, job, 768) for job in JOBS for _ in range(10)]
    started = time.perf_counter()
    loaded = sum(1 for _ in PairLoader(pairs, new_pairs, seed=0).load_from(0))
    loaded_per_second = loaded / (time.perf_counter() - started)
    started = time.perf_counter()
    train(run, draws, pairs, weights, volume)
    minutes = (time.perf_counter() - started) / 60

    samples = defaultdict(list)
    for line in (run / "log.jsonl").read_text().splitlines():
        facts = json.loads(line)
        kind = facts["stage"], len(JOBS[facts["job"]].slots), facts["size"]
        samples[kind].append(facts)
    print(
        f"{torch.cuda.get_device_name()}, {minutes:.1f} minutes with loading and saving\n\n"
        "| Stage | Pictures | Size (px) | Samples | Seconds | Slowest | "
        "Waited for data | Peak memory, first and last ten (GB) |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    usual = {}
    for kind, rows in sorted(samples.items()):
        # The first two of each kind also set up the memory and are slower.
        seconds = [row["seconds"] for row in rows[2:]]
        usual[kind] = statistics.mean(seconds)
        waited = sum(row["waited"] for row in rows[2:]) / sum(seconds)
        peaks = [
            max(row["peak_gb"] for row in part) for part in (rows[:10], rows[-10:])
        ]
        print(
            f"| {' | '.join(map(str, kind))} | {len(rows)} | {usual[kind]:.2f} | "
            f"{max(seconds):.2f} | {waited:.1%} | {peaks[0]:.1f}, {peaks[1]:.1f} |"
        )
    print(
        f"\nThe loader alone makes {loaded_per_second:.1f} samples per second from "
        "pairs that this container never read before. The training came after that, so "
        f"it had them in memory. The GPU takes at most {1 / min(usual.values()):.1f}."
    )
    print("\n| Samples | Hours | USD |\n|---|---|---|")
    for count in (2400, 9000):
        total = sum(
            usual[draw.stage, len(JOBS[draw.job].slots), draw.size]
            for draw in plan_draws()[:count]
        )
        print(f"| {count} | {total / 3600:.2f} | {total * usd_per_second:.2f} |")
