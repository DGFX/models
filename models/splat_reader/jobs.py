import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import modal
from modal.workspace import Workspace

from shared.checks import Checks
from shared.locked_scenes import SCENE_LIST
from shared.modal_jobs import Job, paid, run_job
from shared.spend import PROJECT
from shared.splats import POSITION, ROTATION, SIZE, read_ply

WORK = "splat reader"
DATA = Path("/data")
SCENE = "10T6pHE4lTzb8CxretC33lWF3PLiHGmod"
SCENE_FILE = DATA / "scenes" / SCENE / "splat.ply"
SCENE_BYTES = 426_068_326
SCENE_LINK = (
    "https://huggingface.co/datasets/ai4ce/wanderland/resolve/"
    "2ef8b26ff077af751bb37440b5d8fc6b27f8acbc/data/v1/03_training_ready/"
    f"{SCENE}/3dgs.ply"
)
STORED_SCENE = DATA / "store" / SCENE
MADE_UP = DATA / "made-up"
LITEPT = "bf898d7fd73cc4dbd0cbd4e2897b65f6141824dd"
LITEPT_FOLDER = Path("/litept")
THREADS = 4

app = modal.App()
volume = modal.Volume.from_name(
    f"{PROJECT}-splat-reader", create_if_missing=True, version=2
)
read_only = volume.with_mount_options(read_only=True)


def with_our_code(image: modal.Image) -> modal.Image:
    return image.add_local_python_source("models", "shared").add_local_file(
        SCENE_LIST, "/root/data/test-scenes.json"
    )


plain_image = with_our_code(
    modal.Image.debian_slim(python_version="3.13").uv_pip_install(
        "torch==2.16.0", "numpy==2.5.5", "scipy==1.18.1"
    )
)
spconv_packages = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1")
    .uv_pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .uv_pip_install(
        "torch-scatter==2.1.2+pt29cu126",
        find_links="https://data.pyg.org/whl/torch-2.9.0+cu126.html",
    )
    .uv_pip_install(
        "spconv-cu126==2.3.8",
        "addict==2.4.0",
        "timm==1.0.32",
        "colorhash==3.0.0",
        "numpy==2.5.5",
        "scipy==1.18.1",
    )
)
spconv_image = with_our_code(spconv_packages)
litept_image = with_our_code(
    spconv_packages.run_commands(
        f"git init -q {LITEPT_FOLDER}",
        f"cd {LITEPT_FOLDER} && git fetch -q --depth 1 "
        f"https://github.com/prs-eth/LitePT {LITEPT} && git checkout -q FETCH_HEAD",
    )
)

with plain_image.imports(), spconv_image.imports():
    import torch

    from models.splat_reader import (
        check_inputs,
        check_labels,
        check_network,
        check_store,
        check_training,
        measure,
    )
    from models.splat_reader.stand_ins import ring_of_cameras


def load_splats() -> "check_inputs.SplatArrays":
    splat = read_ply(SCENE_FILE)
    arrays = (
        splat.columns(POSITION),
        splat.columns(SIZE),
        splat.columns(ROTATION),
        splat.opacities(),
        splat.harmonics(),
    )
    return check_inputs.SplatArrays(*map(torch.from_numpy, arrays))


@app.function(image=plain_image, volumes={"/data": volume})
@paid
def download_scene() -> int:
    if not SCENE_FILE.exists():
        SCENE_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SCENE_LINK, SCENE_FILE)
        volume.commit()
    checks = Checks()
    size = SCENE_FILE.stat().st_size
    checks.expect(size == SCENE_BYTES, f"the file has {size:,} bytes")
    return checks.failed


@app.function(image=plain_image, volumes={"/data": read_only})
@paid
def network_slowly() -> int:
    checks = Checks()
    check_network.check_slowly(load_splats().read(), checks)
    return checks.failed


@app.function(image=litept_image, volumes={"/data": read_only})
@paid
def network_against_litept() -> int:
    checks = Checks()
    splats = load_splats()
    scene = splats.to("cuda").read()
    check_network.check_against_litept(scene, LITEPT_FOLDER, checks)
    return checks.failed


@app.function(image=plain_image, volumes={"/data": read_only})
@paid
def input_numbers() -> int:
    checks = Checks()
    check_inputs.check_inputs(load_splats(), checks)
    return checks.failed


@app.function(image=plain_image, volumes={"/data": read_only})
@paid
def labels_and_losses() -> int:
    checks = Checks()
    scene = load_splats().read()
    cameras, _ = ring_of_cameras(scene.splats)
    rows = torch.arange(0, len(scene.splats), 18)
    check_labels.check_labels(scene.splats[rows], cameras, checks)
    return checks.failed


@app.function(image=plain_image, volumes={"/data": volume})
@paid
def store_real_scene() -> int:
    checks = Checks()
    check_store.store_scene(load_splats().read(), STORED_SCENE, checks)
    volume.commit()
    return checks.failed


@app.function(image=plain_image, volumes={"/data": volume})
@paid
def make_up_scenes(numbers: list[int]) -> int:
    failed = check_store.make_up_scenes(STORED_SCENE, MADE_UP, numbers)
    volume.commit()
    return failed


@app.function(image=plain_image, volumes={"/data": volume})
@paid
def interruption(name: str, run: str) -> int:
    checks = Checks()
    trial = getattr(check_training, name)
    check_training.check_interruption(
        trial, STORED_SCENE, DATA / "runs" / run, volume, checks
    )
    return checks.failed


@app.function(image=plain_image, volumes={"/data": volume})
@paid
def stand_ins(run: str) -> int:
    checks = Checks()
    check_training.learn_stand_ins(STORED_SCENE, DATA / "runs" / run, volume, checks)
    return checks.failed


@app.function(image=spconv_image, volumes={"/data": read_only})
@paid
def speed(threads: int, hourly_usd: float) -> int:
    measure.measure_training(sorted(MADE_UP.iterdir()), threads, hourly_usd)
    measure.measure_answers(load_splats(), hourly_usd)
    return 0


@dataclass(frozen=True)
class Command:
    function: modal.Function
    job: Job
    inputs: tuple[tuple, ...] = ((),)


def job(
    name: str, note: str, expected: float, longest: float, **machine: object
) -> Job:
    own = Job(f"splat-reader-{name}", WORK, note, expected, longest)
    return replace(own, **machine)


def speed_on(gpu: str, minutes: float) -> Command:
    own = job(
        f"speed-{gpu.lower()}",
        "seconds, memory and waiting per step and per file",
        minutes,
        2 * minutes,
        gpu=gpu,
        cores=THREADS,
        memory_gib=16,
    )
    hourly_usd = own.hourly_usd(Workspace.from_context().billing.rates())
    return Command(speed, own, ((THREADS, float(hourly_usd)),))


def interruption_on(name: str, trial: str, **machine: object) -> Command:
    run = f"{datetime.now(UTC):%m%d-%H%M%S}"
    own = job(name, "a run that dies and goes on", 3, 10, retries=1, **machine)
    return Command(interruption, own, ((trial, run),))


CPU = {"cores": 4, "memory_gib": 16}
COMMANDS: dict[str, Callable[[], Command]] = {
    "scene": lambda: Command(
        download_scene, job("scene", "downloads the scene of all checks", 1, 5)
    ),
    "network-slowly": lambda: Command(
        network_slowly,
        job("slowly", "our own parts against a slow calculation", 1, 5, **CPU),
    ),
    "network-litept": lambda: Command(
        network_against_litept,
        job(
            "litept",
            "our network with the weights of LitePT, layer by layer",
            4,
            8,
            gpu="T4",
            memory_gib=24,
        ),
    ),
    "inputs": lambda: Command(
        input_numbers,
        job("inputs", "the 32 numbers of moved and turned copies", 1, 6, **CPU),
    ),
    "labels": lambda: Command(
        labels_and_losses,
        job("labels", "turned labels, added damage and losses", 1, 6, **CPU),
    ),
    "store": lambda: Command(
        store_real_scene,
        job("store", "stores one scene with stand-in labels", 1, 6, **CPU),
    ),
    "made-up-scenes": lambda: Command(
        make_up_scenes,
        job("made-up", "160 made-up scenes at full size", 4, 10, containers=4),
        tuple((list(range(first, 160, 4)),) for first in range(4)),
    ),
    "speed-t4": lambda: speed_on("T4", 5),
    "speed-l4": lambda: speed_on("L4", 4),
    "speed-a10": lambda: speed_on("A10", 3),
    "interruption-cpu": lambda: interruption_on("interruption-cpu", "ON_CPU", **CPU),
    "interruption-gpu": lambda: interruption_on(
        "interruption-gpu", "ON_GPU", gpu="T4", memory_gib=16
    ),
    "stand-ins": lambda: Command(
        stand_ins,
        job(
            "stand-ins",
            "learns stand-in labels by heart, no trained model",
            6,
            12,
            gpu="T4",
            retries=1,
            memory_gib=16,
        ),
        ((f"{datetime.now(UTC):%m%d-%H%M%S}",),),
    ),
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"Name one of these commands: {', '.join(COMMANDS)}")
    command = COMMANDS[sys.argv[1]]()
    sys.exit(sum(run_job(command.job, command.function, command.inputs)) > 0)


if __name__ == "__main__":
    main()
