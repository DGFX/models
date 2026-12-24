import argparse
import json
import resource
from typing import Any

import modal

from models.compressor.image import SCENES, gpu_image, scene_volume
from shared.modal_jobs import Job, paid, run_job

with gpu_image.imports():
    from models.compressor.chain import Settings, compress

app = modal.App(include_source=False)


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def compress_on_volume(
    source: str, folder: str, splats: int | None, steps: int, is_dropping_floaters: bool
) -> dict[str, Any]:
    settings = Settings(splats, steps, is_dropping_floaters)
    report = compress(SCENES / source, SCENES / folder, settings)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return {
        "splats given": report.given,
        "splats without floaters": report.without_floaters,
        "splats written": report.written,
        "bytes": {name: file.stat().st_size for name, file in report.files.items()},
        "read back, web-viewer": report.scores,
        "seconds": report.clock.seconds,
        "GPU memory in GiB": report.clock.memory_gib,
        "memory in GiB": round(peak, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compress a splat file on the volume dgfx-models-compressor-scenes."
    )
    parser.add_argument("source", help="the splat file on the volume")
    parser.add_argument("folder", help="the folder on the volume for the three files")
    parser.add_argument("--splats", type=int, help="how many splats stay, all if empty")
    parser.add_argument("--steps", type=int, default=1000, help="0 is the fast mode")
    parser.add_argument("--keep-floaters", action="store_true")
    parser.add_argument("--gpu", default="L4")
    given = parser.parse_args()
    job = Job(
        name="compressor-run",
        work="compressor",
        note=f"compresses {given.source} to {given.splats or 'all'} splats",
        expected_minutes=3,
        max_minutes=12,
        gpu=given.gpu,
        cores=4,
        memory_gib=16,
    )
    inputs = (
        given.source,
        given.folder,
        given.splats,
        given.steps,
        not given.keep_floaters,
    )
    print(json.dumps(run_job(job, compress_on_volume, [inputs])[0], indent=2))


if __name__ == "__main__":
    main()
