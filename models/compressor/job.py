import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from shared.jobs import INPUT, JobFailed, Progress, Step, finish_job, publish
from shared.jobs import run_locked as run
from shared.splat_tools.image import (
    SPLAT_TOOLS,
    SPLAT_TRANSFORM,
    splat_image,
    with_scripts,
)

MOST_SPLATS_FOR_ADAPTIVE = 1 << 21
NOT_REDUCED = "This file could not be reduced. Please try another one."
NOT_WRITTEN = "The small file could not be written. Please try again."

app = modal.App(
    "dgfx-models-compressor",
    tags={"project": "dgfx-models", "model": "compressor"},
    include_source=False,
)


@app.function(
    image=with_scripts(splat_image, "shared/splat_tools", "models/compressor")
    .add_local_python_source("shared")
    .add_local_file(Path(__file__), "/root/models/compressor/job.py"),
    cpu=(4, 4),
    memory=(8192, 8192),
    timeout=900,
    max_containers=5,
    scaledown_window=2,
    restrict_modal_access=True,
    block_network=True,
    single_use_containers=True,
    allow_pickle=False,
)
def compress(file: str, splats: int, settings: dict) -> dict:
    wanted = settings["splats"]
    steps = [
        Step("Removing floaters", 6 + splats * 30e-6),
        Step("Reducing the splats", 2 + splats * 60e-6),
        Step("Writing the file", 4 + min(wanted, splats) * 120e-6),
    ]

    def work(progress: Progress) -> dict:
        prepared = run(
            [
                "node",
                f"{SPLAT_TOOLS}/models/compressor/prepare.mjs",
                str(INPUT / file),
                "input-view",
                "kept.ply",
            ],
            "The floaters could not be removed from this file.",
        )
        publish("input-view", "input-view")
        kept = json.loads(prepared.splitlines()[-1])["splats"]
        if kept == 0:
            raise JobFailed("Nothing is left of this scene without its floaters.")

        small = "kept.ply"
        if kept > wanted:
            progress.begin("Reducing the splats")
            small = "small.ply"
            reduce = (
                "--decimate-adaptive"
                if kept <= MOST_SPLATS_FOR_ADAPTIVE
                else "--decimate"
            )
            run(
                [
                    SPLAT_TRANSFORM,
                    *("-w", "-g", "cpu", "kept.ply"),
                    *(reduce, str(wanted), small),
                ],
                NOT_REDUCED,
            )

        progress.begin("Writing the file")
        with ThreadPoolExecutor() as both:
            sog = both.submit(
                run,
                [SPLAT_TRANSFORM, "-w", "-g", "cpu", small, "result.sog"],
                NOT_WRITTEN,
            )
            view = both.submit(
                run,
                [
                    "node",
                    f"{SPLAT_TOOLS}/shared/splat_tools/view.mjs",
                    small,
                    "result-view",
                ],
                NOT_WRITTEN,
            )
            sog.result()
            written = json.loads(view.result().splitlines()[-1])["splats"]
        publish("result-view", "result-view")
        return {
            "result": "result.sog",
            "bytes": publish("result.sog", "result.sog"),
            "splats": written,
        }

    return finish_job(steps, work)
