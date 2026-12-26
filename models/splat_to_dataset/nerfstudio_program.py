"""Runs Nerfstudio 1.1.5 as a program of its own, in the image of its authors."""

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import modal

LAST_LINES = 40

nerfstudio_image = (
    modal.Image.from_registry(
        "ghcr.io/nerfstudio-project/nerfstudio:1.1.5", add_python="3.13"
    )
    .uv_pip_install("numpy==2.5.5")
    .add_local_python_source("shared", "models")
)


class ProgramError(Exception):
    pass


def call(*command: str | Path) -> str:
    """Runs a program of the image without the Python paths of our own code."""
    outside = {
        name: value
        for name, value in os.environ.items()
        if name not in ("PYTHONPATH", "PYTHONHOME")
    }
    done = subprocess.run(
        [str(word) for word in command],
        env=outside,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if done.returncode:
        last = "\n".join(done.stdout.splitlines()[-LAST_LINES:])
        raise ProgramError(f"{command[0]} ended with {done.returncode}:\n{last}")
    return done.stdout


def train(
    data: Path,
    output: Path,
    steps: int,
    data_flags: Sequence[str] = (),
    flags: Sequence[str] = (),
) -> Path:
    """Trains `splatfacto` and returns the path of its settings."""
    call(
        *("ns-train", "splatfacto", "--data", data, "--output-dir", output),
        *("--experiment-name", "scene", "--timestamp", "run"),
        *("--max-num-iterations", str(steps)),
        *("--viewer.quit-on-train-completion", "True"),
        *flags,
        *(("nerfstudio-data", *data_flags) if data_flags else ()),
    )
    return output / "scene" / "splatfacto" / "run" / "config.yml"
