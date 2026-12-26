import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any

import modal
from modal.workspace import Workspace

from models.compressor.drawings import BROWSER, CONVERTER, DRAWING
from models.compressor.image import SCENES, gpu_image, scene_volume
from models.compressor.scenes import WANDERLAND, WRONG_PHOTOS
from models.compressor.thin_with_tool import SIZES
from shared.modal_jobs import Job, paid, run_job

with gpu_image.imports():
    import numpy as np
    import torch
    from PIL import Image

    from models.compressor.correct import Targets
    from models.compressor.exam import (
        Exam,
        cameras_of,
        draw,
        evenly,
        grade,
        open_exam,
    )
    from models.compressor.infer import (
        CAMERAS,
        Clock,
        Scene,
        corrected,
        draft,
        flag_all_but,
        look_around,
        targets_of,
        tensors_of,
        thin,
    )
    from models.compressor.sog import Packed, sog_files, sog_size, write_sog
    from models.compressor.thin import BY_VIEWS, THINNINGS, Thinned
    from models.compressor.tool import CUDA_PALETTE, splat_transform
    from shared.converter import read_splat
    from shared.renderer import SplatTensors, to_tensors

MIDDLE = 500_000
ALL = 0
ENTRIES = 16384
STEPS = 500
VIEWS = 8
CLOSE = 0.015
FIRST_GUESS = {1_000_000: 1_184_000, 500_000: 617_000, 250_000: 339_000}
PICTURES = "comparison"
METRICS = (
    ("PSNR", "psnr", ".2f"),
    ("SSIM", "ssim", ".4f"),
    ("LPIPS alex", "lpips_alex", ".4f"),
    ("LPIPS vgg", "lpips_vgg", ".4f"),
)
INPUT = "input"
TOOL = "tool"
FAST = "fast"
OURS = "ours"

Row = dict[str, Any]
Seconds = dict[str, float]

app = modal.App(include_source=False)


@dataclass(frozen=True)
class Stop:
    size: int
    splats: "SplatTensors"
    packed: "Packed"
    files: dict[str, bytes]
    seconds: Seconds


@dataclass
class Bench:
    scene: str
    exam: "Exam"
    rows: list[Row] = field(default_factory=list)

    def save_pictures(self, name: str, pictures: list["np.ndarray"]) -> None:
        folder = SCENES / PICTURES
        folder.mkdir(exist_ok=True)
        for at, pixels in enumerate(pictures):
            file = folder / f"{self.scene}-{at}-{name}.png"
            Image.fromarray(pixels).save(file, compress_level=1)

    def add_row(
        self,
        way: str,
        size: int,
        splats: int,
        file: Path,
        seconds: Seconds,
        pictures: dict[str, list["np.ndarray"]],
    ) -> None:
        row = {
            "scene": self.scene,
            "size": size,
            "way": way,
            "splats": splats,
            "bytes": file.stat().st_size,
            "seconds": seconds,
            **{name: grade(drawn, self.exam, name) for name, drawn in pictures.items()},
        }
        print(json.dumps(row), flush=True)
        self.rows.append(row)

    def judge(
        self,
        way: str,
        size: int,
        file: Path,
        seconds: Seconds,
        drawings: Sequence[str] = (BROWSER,),
    ) -> None:
        splats = to_tensors(read_splat(file))
        pictures = {
            drawing: draw(splats, self.exam.cameras, drawing) for drawing in drawings
        }
        self.add_row(way, size, len(splats.positions), file, seconds, pictures)
        if size == MIDDLE and way in (TOOL, FAST, OURS):
            self.save_pictures(way, pictures[BROWSER])

    def judge_tool(self, size: int) -> int:
        source = SCENES / self.scene / f"tool/{size}.ply"
        file, times = source.with_suffix(".sog"), source.with_suffix(".sog.json")
        if not times.exists():
            entries = ("--sh-palette-size", str(ENTRIES))
            effort = splat_transform(*entries, source, file, program=CUDA_PALETTE)
            times.write_text(json.dumps(asdict(effort)))
        seconds = {
            "thin": json.loads(source.with_suffix(".json").read_text())["seconds"],
            "write": json.loads(times.read_text())["seconds"],
        }
        self.judge(TOOL, size, file, seconds, (BROWSER, CONVERTER))
        return file.stat().st_size

    def judge_files(
        self,
        way: str,
        size: int,
        files: dict[str, bytes],
        seconds: Seconds,
        drawings: Sequence[str] = (BROWSER,),
    ) -> None:
        file = Path("/tmp/ours.sog")
        write_sog(file, files)
        self.judge(way, size, file, seconds, drawings)

    def judge_corrected(
        self,
        way: str,
        stop: Stop,
        targets: "Targets",
        before: Seconds,
        steps: int = STEPS,
        drawings: Sequence[str] = (BROWSER,),
    ) -> None:
        clock = Clock()
        files = written(corrected(stop.packed, targets, steps, clock), clock)
        seconds = before | stop.seconds | clock.seconds
        self.judge_files(way, stop.size, files, seconds, drawings)


def written(packed: "Packed", clock: "Clock") -> dict[str, bytes]:
    with clock.step("write"):
        return sog_files(packed)


def stop_with(scene: "Scene", size: int, thinned: "Thinned", spent: Seconds) -> Stop:
    clock = Clock(dict(spent))
    packed = draft(scene, thinned, clock)
    files = written(packed, clock)
    return Stop(size, thinned[0], packed, files, clock.seconds)


def stop_at_bytes(
    scene: "Scene", size: int, goal: int, splats: "SplatTensors", spent: Seconds
) -> Stop:
    count = FIRST_GUESS[size]
    while True:
        most = len(splats.positions)
        clock = Clock(dict(spent))
        thinned = thin(scene, splats, min(count, most), clock)
        stop = stop_with(scene, size, thinned, clock.seconds)
        share = sog_size(stop.files) / goal
        if abs(share - 1) <= CLOSE or (share < 1 and count >= most):
            return stop
        if share > 1:
            splats, spent = thinned[0], clock.seconds
        count = round(len(thinned[0].positions) / share)


def stop_through(
    scene: "Scene", size: int, counts: list[int], thinning: str = "merge by views"
) -> Stop:
    clock = Clock()
    thinned = scene.wanted, torch.ones_like(scene.wanted.opacities)
    for count in counts:
        thinned = thin(scene, thinned[0], count, clock, thinning)
    return stop_with(scene, size, thinned, clock.seconds)


def change_one_step(
    bench: Bench, around: "Scene", real: "Scene", stops: list[Stop], before: Seconds
) -> None:
    middle = next(stop for stop in stops if stop.size == MIDDLE)
    counts = [len(stop.splats.positions) for stop in stops if stop.size >= MIDDLE]
    along = targets_of(real, STEPS, Clock())
    stop = stop_through(real, MIDDLE, counts)
    bench.judge_corrected(f"{OURS}, real cameras", stop, along, before)
    more = targets_of(around, 2 * STEPS, Clock())
    bench.judge_corrected(f"{OURS}, twice the steps", middle, more, before, 2 * STEPS)
    for thinning in THINNINGS:
        if thinning != BY_VIEWS:
            stop = stop_through(around, MIDDLE, counts, thinning)
            name = f"{FAST}, {thinning}"
            bench.judge_files(name, MIDDLE, stop.files, before | stop.seconds)


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def compare_scene(scene: str, is_closer: bool) -> list[Row]:
    folder = SCENES / scene
    source = folder / "3dgs.ply"
    given = tensors_of(read_splat(source))
    is_flagged = flag_all_but(np.load(folder / "kept-rows.npy"), len(given.positions))
    bench = Bench(scene, open_exam(folder, given, VIEWS))
    pictures = bench.exam.renders[BROWSER]
    bench.save_pictures(INPUT, pictures)
    bench.add_row(INPUT, ALL, len(given.positions), source, {}, {BROWSER: pictures})

    ready = Clock()
    around = look_around(given, is_flagged, ready)
    around = replace(around, wanted=tensors_of(read_splat(folder / "wanted.ply")))
    looking = Clock(dict(ready.seconds))
    targets = targets_of(around, STEPS, looking)
    seen = draw(around.wanted, evenly(around.cameras, 32), DRAWING)
    bench.save_pictures("camera", [pixels[::4, ::4] for pixels in seen])

    stops: list[Stop] = []
    splats, spent = around.wanted, {}
    for size in SIZES:
        stop = stop_at_bytes(around, size, bench.judge_tool(size), splats, spent)
        splats, spent = stop.splats, {"thin": stop.seconds["thin"]}
        stops.append(stop)
        bench.judge_files(FAST, size, stop.files, ready.seconds | stop.seconds)
        drawings = (BROWSER, CONVERTER) if size == MIDDLE else (BROWSER,)
        bench.judge_corrected(OURS, stop, targets, looking.seconds, STEPS, drawings)

    if is_closer:
        cameras = evenly(cameras_of(folder, "train"), CAMERAS)
        real = look_around(given, is_flagged, Clock(), cameras)
        change_one_step(bench, around, real, stops, looking.seconds)
    return bench.rows


def usd(row: Row, prices: dict[str, Decimal]) -> float:
    place = "CPU" if row["way"] == TOOL else "GPU"
    return sum(
        seconds * float(prices[place if step == "thin" else "GPU"]) / 3600
        for step, seconds in row["seconds"].items()
    )


def score_cells(rows: list[Row], drawing: str, truth: str, suffix: str) -> list[str]:
    scores = [row[drawing][truth] for row in rows]
    return [
        f"{fmean(score[metric + suffix] for score in scores):{form}}" if scores else "-"
        for _, metric, form in METRICS
    ]


def table(rows: list[Row], drawing: str) -> str:
    groups: dict[tuple[int, str], list[Row]] = {}
    for row in rows:
        if drawing in row:
            groups.setdefault((row["size"], row["way"]), []).append(row)
    names = [name for name, _, _ in METRICS]
    header = ["Size", "Way", "Splats", "MB", *names]
    header += [f"{name}, photos" for name in names] + ["Seconds", "USD"]
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    for (size, way), group in groups.items():
        cells = [
            f"{size:,}" if size else "all",
            way,
            f"{fmean(row['splats'] for row in group):,.0f}",
            f"{fmean(row['bytes'] for row in group) / 1e6:.2f}",
        ]
        with_photos = [row for row in group if row["scene"] not in WRONG_PHOTOS]
        cells += score_cells(group, drawing, "renders", "")
        cells += score_cells(with_photos, drawing, "photos", "_in_mask")
        cells.append(f"{fmean(sum(row['seconds'].values()) for row in group):.0f}")
        cells.append(f"{fmean(row['usd'] for row in group):.4f}")
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def tables(rows: list[Row]) -> str:
    scenes = list(dict.fromkeys(row["scene"] for row in rows))
    common = [row for row in rows if row["way"] in (INPUT, TOOL, FAST, OURS)]
    parts = [(f"Mean over {', '.join(scenes)}", common)]
    parts += [(scene, [r for r in rows if r["scene"] == scene]) for scene in scenes]
    return "\n\n".join(
        f"{title}, `{drawing}`\n\n{table(chosen, drawing)}"
        for drawing in (BROWSER, CONVERTER)
        for title, chosen in parts
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare our files with those of splat-transform at equal bytes. "
        "Without scenes it only writes the tables of the results in the folder."
    )
    parser.add_argument("output", type=Path, help="the folder for the results")
    parser.add_argument("scenes", nargs="*", help=f"some of {', '.join(WANDERLAND)}")
    parser.add_argument(
        "--closer", nargs="*", default=[], help="scenes to change single steps on too"
    )
    given = parser.parse_args()
    if given.scenes:
        job = Job(
            name="compressor-compare",
            work="compressor",
            note=f"our files against the public tool on {', '.join(given.scenes)}",
            expected_minutes=1 + 4 * len(given.scenes) + 3 * len(given.closer),
            max_minutes=3 + 5 * len(given.scenes) + 4 * len(given.closer),
            gpu="L4",
            cores=4,
            memory_gib=16,
        )
        inputs = [(scene, scene in given.closer) for scene in given.scenes]
        rates = Workspace.from_context().billing.rates()
        prices = {
            "GPU": job.hourly_usd(rates),
            "CPU": replace(job, gpu="CPU", cores=2, memory_gib=6).hourly_usd(rates),
        }
        given.output.mkdir(parents=True, exist_ok=True)
        for rows in run_job(job, compare_scene, inputs):
            priced = [{**row, "usd": usd(row, prices)} for row in rows]
            file = given.output / f"{rows[0]['scene']}.json"
            file.write_text(json.dumps(priced, indent=1))

    files = sorted(given.output.glob("*.json"))
    text = tables([row for file in files for row in json.loads(file.read_text())])
    (given.output / "tables.md").write_text(f"{text}\n")
    print(text)


if __name__ == "__main__":
    main()
