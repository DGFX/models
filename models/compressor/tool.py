import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models.compressor.image import TOOLS
from shared.splats import POSITION, ROTATION, SIZE, Splat

UNCHANGED = "splat-transform"
ONE_BLOCK = "splat-transform-one-block"
CUDA_PALETTE = "splat-transform-cuda"
OPACITIES = ("opacity", "opacity_linear")


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Effort:
    seconds: float
    core_seconds: float
    memory_gib: float


def run(*command: str | Path) -> Effort:
    started = time.monotonic()
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [str(word) for word in command], stdout=log, stderr=subprocess.STDOUT
        )
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode != 0:
            log.seek(0)
            message = log.read().decode(errors="replace").strip()[-2000:]
            raise ToolError(f"{command[0]} ended with {process.returncode}: {message}")
    return Effort(
        seconds=time.monotonic() - started,
        core_seconds=usage.ru_utime + usage.ru_stime,
        memory_gib=usage.ru_maxrss / 2**20,
    )


def splat_transform(*arguments: str | Path, program: str = ONE_BLOCK) -> Effort:
    return run(program, "--quiet", "--overwrite", "--gpu", "cpu", *arguments)


def thin(source: Path, target: Path, count: int, program: str = ONE_BLOCK) -> Effort:
    return splat_transform(
        source, "--decimate-adaptive", str(count), target, program=program
    )


def rows_without_floaters(splat: Splat) -> np.ndarray:
    opacity = [name for name in OPACITIES if name in splat.names]
    names = [*POSITION, *ROTATION, *SIZE, *opacity]
    with tempfile.TemporaryDirectory() as folder:
        columns, rows = Path(folder, "columns"), Path(folder, "rows")
        columns.write_bytes(splat.columns(names).T.astype("<f4").tobytes())
        run("node", TOOLS / "models/compressor/keep-rows.mjs", columns, rows, *names)
        return np.fromfile(rows, "<u4")
