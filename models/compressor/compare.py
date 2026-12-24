import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from statistics import fmean
from typing import Any

import modal
from modal.workspace import Workspace

from models.compressor.drawings import BROWSER, CONVERTER, DRAWING
from models.compressor.image import SCENES, gpu_image, scene_volume
from models.compressor.scenes import WANDERLAND
from models.compressor.thin_with_tool import SIZES
from shared.evaluation import Evaluation, Method, View, write_evaluation
from shared.modal_jobs import Job, paid, run_job

with gpu_image.imports():
    import numpy as np
    import torch
    from PIL import Image

    from models.compressor.chain import (
        CAMERAS,
        Clock,
        Draft,
        Scene,
        corrected,
        draft,
        look_around,
        targets_of,
        tensors_of,
        thin,
    )
    from models.compressor.correct import Targets
    from models.compressor.exam import (
        Exam,
        cameras_of,
        draw,
        evenly,
        grade,
        open_exam,
    )
    from models.compressor.sog import sog_files, sog_size, write_sog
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
BYTES_PER_SPLAT = 11.8
EVALUATION = "evaluation"
CREDIT = "Scenes: Wanderland by the AI4CE lab, Apache-2.0"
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
    draft: "Draft"
    files: dict[str, bytes]
    seconds: Seconds


@dataclass
class Bench:
    scene: str
    exam: "Exam"
    rows: list[Row] = field(default_factory=list)

    def save_pictures(self, name: str, pictures: list["np.ndarray"]) -> None:
        folder = SCENES / EVALUATION / "pictures"
        folder.mkdir(parents=True, exist_ok=True)
        for at, pixels in enumerate(pictures):
            file = folder / f"{self.scene}-{at}-{name}.png"
            Image.fromarray(pixels).save(file, compress_level=1)

    def judge(
        self,
        way: str,
        size: int,
        splats: "SplatTensors",
        file: Path,
        seconds: Seconds,
        drawings: Sequence[str] = (BROWSER,),
    ) -> None:
        pictures = {
            drawing: draw(splats, self.exam.cameras, drawing) for drawing in drawings
        }
        row = {
            "scene": self.scene,
            "size": size,
            "way": way,
            "splats": len(splats.positions),
            "bytes": file.stat().st_size,
            "seconds": seconds,
            **{name: grade(drawn, self.exam, name) for name, drawn in pictures.items()},
        }
        print(json.dumps(row), flush=True)
        self.rows.append(row)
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
        splats = to_tensors(read_splat(file))
        self.judge(TOOL, size, splats, file, seconds, (BROWSER, CONVERTER))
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
        splats = to_tensors(read_splat(file))
        self.judge(way, size, splats, file, seconds, drawings)
        if CONVERTER in drawings:
            marked = replace(splats, trained_with="antialiased")
            name = f"{way}, marked antialiased"
            self.judge(name, size, marked, file, seconds, (CONVERTER,))

    def judge_corrected(
        self,
        way: str,
        stop: Stop,
        targets: "Targets",
        before: Seconds,
        steps: int = STEPS,
        drawings: Sequence[str] = (BROWSER,),
        *,
        is_rounding: bool = True,
        is_palette_tuned: bool = True,
    ) -> None:
        clock = Clock()
        result = corrected(
            stop.draft,
            targets,
            steps,
            clock,
            is_rounding=is_rounding,
            is_palette_tuned=is_palette_tuned,
        )
        files = written(result, clock)
        seconds = before | stop.seconds | clock.seconds
        self.judge_files(way, stop.size, files, seconds, drawings)


def written(result: "Draft", clock: "Clock") -> dict[str, bytes]:
    with clock.step("write"):
        return sog_files(result.packed, result.rounding)


def stop_with(scene: "Scene", size: int, thinned: "Thinned", spent: Seconds) -> Stop:
    clock = Clock(dict(spent))
    result = draft(scene, thinned, clock)
    files = written(result, clock)
    return Stop(size, thinned[0], result, files, clock.seconds)


def stop_at_bytes(
    scene: "Scene",
    size: int,
    goal: int,
    splats: "SplatTensors",
    spent: Seconds,
    bytes_per_splat: float,
) -> Stop:
    count = goal / bytes_per_splat
    while True:
        most = len(splats.positions)
        clock = Clock(dict(spent))
        thinned = thin(scene, splats, min(round(count), most), clock)
        stop = stop_with(scene, size, thinned, clock.seconds)
        share = sog_size(stop.files) / goal
        if abs(share - 1) <= CLOSE or (share < 1 and count >= most):
            return stop
        if share > 1:
            splats, spent = thinned[0], clock.seconds
        count = len(thinned[0].positions) / share


def stop_through(
    scene: "Scene", size: int, counts: list[int], thinning: str = "merge by views"
) -> Stop:
    clock = Clock()
    thinned = scene.wanted, torch.ones_like(scene.wanted.opacities)
    for count in counts:
        thinned = thin(scene, thinned[0], count, clock, thinning)
    return stop_with(scene, size, thinned, clock.seconds)


def leave_out_steps(
    bench: Bench, scene: "Scene", stops: list[Stop], targets: "Targets", before: Seconds
) -> None:
    middle = next(stop for stop in stops if stop.size == MIDDLE)
    name = f"{OURS}, no rounding in the loop"
    bench.judge_corrected(name, middle, targets, before, is_rounding=False)
    name = f"{OURS}, palette not tuned"
    bench.judge_corrected(name, middle, targets, before, is_palette_tuned=False)
    more = targets_of(scene, 2 * STEPS, Clock())
    name = f"{OURS}, twice the steps"
    bench.judge_corrected(name, middle, more, before, 2 * STEPS)
    counts = [len(stop.splats.positions) for stop in stops if stop.size >= MIDDLE]
    for thinning in THINNINGS:
        if thinning != BY_VIEWS:
            stop = stop_through(scene, MIDDLE, counts, thinning)
            name = f"{FAST}, {thinning}"
            bench.judge_files(name, MIDDLE, stop.files, before | stop.seconds)
    stop = stop_through(scene, ALL, [len(scene.wanted.positions)])
    bench.judge_files(f"{FAST}, all splats", ALL, stop.files, before | stop.seconds)


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def compare_scene(scene: str, is_closer: bool) -> list[Row]:
    folder = SCENES / scene
    source = folder / "3dgs.ply"
    given = tensors_of(read_splat(source))
    is_flagged = torch.ones(len(given.positions), dtype=torch.bool)
    is_flagged[torch.from_numpy(np.load(folder / "kept-rows.npy").astype(int))] = False
    is_flagged = is_flagged.cuda()
    bench = Bench(scene, open_exam(folder, given, VIEWS))
    bench.save_pictures("input", bench.exam.renders[BROWSER])
    bench.save_pictures("photo", bench.exam.photos)
    bench.save_pictures("mask", [mask.astype("u1") * 255 for mask in bench.exam.masks])
    bench.judge(INPUT, ALL, given, source, {})

    ready = Clock()
    around = look_around(given, is_flagged, ready)
    looking = Clock(dict(ready.seconds))
    targets = targets_of(around, STEPS, looking)
    seen = draw(around.wanted, evenly(around.cameras, 32), DRAWING)
    bench.save_pictures("camera", [pixels[::4, ::4] for pixels in seen])

    stops: list[Stop] = []
    splats, spent, bytes_per_splat = around.wanted, {}, BYTES_PER_SPLAT
    for size in SIZES:
        goal = bench.judge_tool(size)
        stop = stop_at_bytes(around, size, goal, splats, spent, bytes_per_splat)
        splats, spent = stop.splats, {"thin": stop.seconds["thin"]}
        bytes_per_splat = sog_size(stop.files) / len(splats.positions)
        stops.append(stop)
        bench.judge_files(FAST, size, stop.files, ready.seconds | stop.seconds)
        is_shown_twice = is_closer and size == MIDDLE
        drawings = (BROWSER, CONVERTER) if is_shown_twice else (BROWSER,)
        bench.judge_corrected(OURS, stop, targets, looking.seconds, drawings=drawings)

    if is_closer:
        cameras = evenly(cameras_of(folder, "train"), CAMERAS)
        real = look_around(given, is_flagged, Clock(), cameras)
        counts = [len(stop.splats.positions) for stop in stops if stop.size >= MIDDLE]
        stop = stop_through(real, MIDDLE, counts)
        name = f"{OURS}, real cameras"
        along = targets_of(real, STEPS, Clock())
        bench.judge_corrected(name, stop, along, looking.seconds)
        leave_out_steps(bench, around, stops, targets, looking.seconds)
    return bench.rows


def usd(row: Row, prices: dict[str, Decimal]) -> float:
    place = "CPU" if row["way"] == TOOL else "GPU"
    return sum(
        seconds * float(prices[place if step == "thin" else "GPU"]) / 3600
        for step, seconds in row["seconds"].items()
    )


def table(rows: list[Row], drawing: str, prices: dict[str, Decimal]) -> str:
    metrics = (
        ("PSNR", "psnr", ".2f"),
        ("SSIM", "ssim", ".4f"),
        ("LPIPS alex", "lpips_alex", ".4f"),
        ("LPIPS vgg", "lpips_vgg", ".4f"),
    )
    groups: dict[tuple[int, str], list[Row]] = {}
    for row in rows:
        if drawing in row:
            groups.setdefault((row["size"], row["way"]), []).append(row)
    names = [name for name, _, _ in metrics]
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
        for truth, suffix in (("renders", ""), ("photos", "_in_mask")):
            cells += [
                f"{fmean(row[drawing][truth][metric + suffix] for row in group):{form}}"
                for _, metric, form in metrics
            ]
        cells.append(f"{fmean(sum(row['seconds'].values()) for row in group):.0f}")
        cells.append(f"{fmean(usd(row, prices) for row in group):.4f}")
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def tables(rows: list[Row], prices: dict[str, Decimal]) -> str:
    scenes = list(dict.fromkeys(row["scene"] for row in rows))
    common = [row for row in rows if row["way"] in (INPUT, TOOL, FAST, OURS)]
    parts = [
        (f"Mean over {', '.join(scenes)}, `{BROWSER}`", common, BROWSER),
        *(
            (f"{scene}, `{BROWSER}`", [r for r in rows if r["scene"] == scene], BROWSER)
            for scene in scenes
        ),
        *(
            (
                f"{scene}, `{CONVERTER}`",
                [row for row in rows if row["scene"] == scene],
                CONVERTER,
            )
            for scene in scenes
        ),
    ]
    return "\n\n".join(
        f"{title}\n\n{table(chosen, drawing, prices)}"
        for title, chosen, drawing in parts
    )


def order_evaluation(scenes: list[str], truth: str, mask: str | None) -> bytes:
    def file(scene: str, at: int, name: str) -> str:
        return f"../pictures/{scene}-{at}-{name}.png"

    return write_evaluation(
        Evaluation(
            work="compressor",
            held_out="kept-out left cameras of the source, 4 per scene",
            credit=CREDIT,
            methods={
                "ours": Method("Ours, corrected", BROWSER),
                "baseline": Method("splat-transform 3.13.1, same bytes", BROWSER),
                "fast": Method("Ours, fast", BROWSER),
            },
            views=tuple(
                View(
                    scene=scene,
                    name=f"view {at}",
                    distance="near",
                    truth=file(scene, at, truth),
                    pictures={
                        "ours": file(scene, at, OURS),
                        "baseline": file(scene, at, TOOL),
                        "fast": file(scene, at, FAST),
                    },
                    mask=mask and file(scene, at, mask),
                )
                for scene in scenes
                for at in range(0, VIEWS, 2)
            ),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare our files with those of splat-transform at equal bytes."
    )
    parser.add_argument("output", type=Path, help="the folder for the results")
    parser.add_argument("scenes", nargs="*", help=f"some of {', '.join(WANDERLAND)}")
    parser.add_argument(
        "--closer", nargs="*", default=[], help="scenes to leave out each step on too"
    )
    given = parser.parse_args()
    job = Job(
        name="compressor-compare",
        work="compressor",
        note=f"our files against the public tool on {', '.join(given.scenes)}",
        expected_minutes=1 + 4 * len(given.scenes) + 3 * len(given.closer),
        max_minutes=3 + 5 * len(given.scenes) + 4 * len(given.closer),
        gpu="L4",
        cores=2,
        memory_gib=16,
    )
    given.output.mkdir(parents=True, exist_ok=True)
    inputs = [(scene, scene in given.closer) for scene in given.scenes]
    if inputs:
        for rows in run_job(job, compare_scene, inputs):
            file = given.output / f"{rows[0]['scene']}.json"
            file.write_text(json.dumps(rows, indent=1))

    files = {file.stem: file for file in sorted(given.output.glob("*.json"))}
    rows = [row for file in files.values() for row in json.loads(file.read_text())]
    rates = Workspace.from_context().billing.rates()
    prices = {
        "GPU": job.hourly_usd(rates),
        "CPU": replace(job, gpu="CPU", cores=2, memory_gib=6).hourly_usd(rates),
    }
    text = tables(rows, prices)
    (given.output / "tables.md").write_text(f"{text}\n")
    print(text)
    with scene_volume.batch_upload(force=True) as batch:
        for truth, mask in (("input", None), ("photo", "mask")):
            order = BytesIO(order_evaluation(list(files), truth, mask))
            batch.put_file(order, f"/{EVALUATION}/{truth}/evaluation.json")


if __name__ == "__main__":
    main()
