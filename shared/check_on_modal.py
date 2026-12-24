import sys
import tempfile
from pathlib import Path

import modal

from shared import check_cameras, check_files
from shared.cameras import read_colmap, write_colmap
from shared.checks import Checks
from shared.modal_jobs import Job, paid, run_job

app = modal.App()
image = (
    modal.Image.from_registry("node:22-bookworm-slim", add_python="3.13")
    .apt_install("ca-certificates")
    .run_commands(
        "npm install --global --ignore-scripts @playcanvas/splat-transform@3.13.1"
    )
    .uv_pip_install("numpy==2.5.5", "pycolmap==4.2.1")
    .add_local_python_source("shared")
)
with image.imports():
    import pycolmap


def check_with_colmap() -> Checks:
    checks = Checks()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        check_cameras.download(folder)

        def written_by_colmap(source: str) -> Path:
            target = folder / f"{source}-by-colmap"
            target.mkdir()
            pycolmap.Reconstruction(folder / source).write_binary(target)
            return target

        original = written_by_colmap("poster")
        ours = read_colmap(folder / "poster")
        for kind in ("binary", "text"):
            write_colmap(folder / kind, ours, as_text=kind == "text")
            checks.expect(
                check_cameras.same_files(written_by_colmap(kind), original),
                f"COLMAP {pycolmap.__version__} reads our {kind} files of poster and "
                "writes the same bytes as from the original files",
            )

        (folder / "their-text").mkdir()
        pycolmap.Reconstruction(folder / "poster").write_text(folder / "their-text")
        for source in ("their-text", original.name):
            write_colmap(folder / f"{source}-by-us", read_colmap(folder / source))
        checks.expect(
            check_cameras.same_files(
                folder / "their-text-by-us", folder / f"{original.name}-by-us"
            ),
            "we read the same values from COLMAP's own text files and binary files",
        )
    return checks


@app.function(image=image)
@paid
def run_check(name: str) -> int:
    check = {
        "files": check_files.check_all,
        "cameras": check_cameras.check_all,
        "colmap": check_with_colmap,
    }[name]
    return check().failed


def main() -> None:
    job = Job(
        name="check-files-and-cameras",
        work="shared base",
        note="the checks of the file and camera code",
        expected_minutes=3,
        max_minutes=15,
        memory_gib=4,
        containers=3,
    )
    failed = sum(run_job(job, run_check, [("files",), ("cameras",), ("colmap",)]))
    if failed:
        sys.exit(f"{failed} checks failed.")
    print("All checks hold.")
