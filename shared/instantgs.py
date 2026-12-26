import json
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import modal
import numpy as np

from shared.cameras import read_colmap, write_colmap
from shared.locked_scenes import TestScene, read_scene_list
from shared.splats import Splat, read_ply_header

COMMIT = "3badeb6736958277c60e8d9c9ec4f82c18b8de45"
CODE = "/instantgs"
PYTHON = "/opt/instantgs/bin/python"
RELEASES = "https://github.com/mamba-org/micromamba-releases/releases/download"
MICROMAMBA = f"{RELEASES}/2.10.0-1/micromamba-linux-64"
MICROMAMBA_SHA256 = "73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d"
NOTE = "comment made with InstantGS, for tests and comparisons only"

instantgs_image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "curl")
    .uv_pip_install("numpy==2.5.5")
    .run_commands(
        f"curl -fsSL -o /usr/local/bin/micromamba {MICROMAMBA}",
        f"echo '{MICROMAMBA_SHA256}  /usr/local/bin/micromamba' | sha256sum --check",
        "chmod +x /usr/local/bin/micromamba",
        f"git clone -q https://github.com/jonggul2/InstantGS.git {CODE}",
        f"git -C {CODE} checkout -q {COMMIT}",
    )
    .run_commands(
        f"head -n -2 {CODE}/environment.yml > /tmp/packages.yml",
        "CONDA_OVERRIDE_CUDA=12.9 "
        "micromamba create -y -q -p /opt/instantgs -f /tmp/packages.yml",
    )
    .run_commands(
        f"cd {CODE} && MAX_JOBS=8 TORCH_CUDA_ARCH_LIST='8.6;8.9' "
        "micromamba run -p /opt/instantgs python -m pip install ."
    )
)


class EngineRefusedError(Exception):
    pass


@dataclass(frozen=True)
class InstantFit:
    splat: Splat
    training_seconds: float
    memory_gb: float


def write_photos_to_fit(scene: TestScene, folder: Path) -> None:
    (folder / "images").mkdir(parents=True)
    everything = read_colmap(scene.folder / "sparse" / "0")
    photos = {}
    for number, photo in everything.photos.items():
        if photo.name in scene.cameras:
            flat_name = f"{number:06}{Path(photo.name).suffix}"
            (folder / "images" / flat_name).symlink_to(scene.photos / photo.name)
            photos[number] = replace(photo, name=flat_name)
    write_colmap(folder / "sparse" / "0", replace(everything, photos=photos))


def settings_of_the_authors(scene: TestScene, preset: str) -> list[str]:
    question = f"full_eval.training_settings({preset!r}, '', '', '')"
    answer = subprocess.run(
        [PYTHON, "-c", f"import json, full_eval; print(json.dumps({question}))"],
        cwd=CODE,
        check=True,
        capture_output=True,
        text=True,
    )
    iterations, groups = json.loads(answer.stdout)
    kind = "indoor"
    if scene.name.split("/")[1] in groups["mipnerf360_outdoor"][1]:
        kind = "outdoor"
    _, _, settings = groups[f"mipnerf360_{kind}"]
    return ["--iterations", str(iterations), *settings, "--images", "images"]


def read_result(path: Path) -> Splat:
    header = read_ply_header(path)
    vertex, blocks = header.elements
    rows = np.fromfile(path, vertex.dtype, vertex.count, offset=header.size)
    exponents = np.fromfile(
        path, blocks.dtype, blocks.count, offset=header.size + rows.nbytes
    )
    names = vertex.dtype.names or ()
    table = np.empty(len(rows), np.dtype([(name, "<f4") for name in names]))
    for name in names:
        table[name] = rows[name]
        if name.startswith("f_rest_"):
            by_row = exponents[name].repeat(32)[: len(rows)]
            table[name] = np.ldexp(table[name], by_row)
    return Splat(table, (NOTE,)).with_drawing("antialiased")


def fit_with_instantgs(scene: TestScene, folder: Path, preset: str) -> InstantFit:
    if scene.name not in read_scene_list()["scenes"]:
        raise EngineRefusedError(
            f"InstantGS may not fit {scene.name}: parts of it come from code that "
            "forbids commercial use, so it only makes splats of the locked test "
            "scenes. Use shared/fitting.py."
        )
    write_photos_to_fit(scene, folder / "scene")
    whole_splats = ["--compact_box_mult", "1"]
    subprocess.run(
        [PYTHON, "-u", "train.py", "-s", folder / "scene", "-m", folder / "result"]
        + settings_of_the_authors(scene, preset)
        + whole_splats,
        cwd=CODE,
        check=True,
    )
    (numbers,) = json.loads((folder / "result" / "results.json").read_text()).values()
    (file,) = (folder / "result").glob("point_cloud/*/point_cloud.ply")
    return InstantFit(
        read_result(file),
        numbers["train_time_sec"],
        numbers["peak_memory_bytes"] / 1e9,
    )
