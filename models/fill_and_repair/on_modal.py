from pathlib import Path

import modal

from models.fill_and_repair.jobs import KLEIN
from shared.locked_scenes import SCENE_LIST
from shared.modal_jobs import paid

DIFFUSERS = "e4de37173a69081565cd9f93feb7861351122423"
FILES = Path("/files")
SCENES = Path("/scenes")
WEIGHTS = FILES / "weights"
PAIRS = FILES / "pairs"
MADE_UP = PAIRS / "made-up"
RUNS = FILES / "runs"

app = modal.App()
files = modal.Volume.from_name("dgfx-models-fill-and-repair", create_if_missing=True)
scenes = modal.Volume.from_name("dgfx-models-training-scenes")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install(
        "accelerate==1.16.0",
        f"diffusers @ https://github.com/huggingface/diffusers/archive/{DIFFUSERS}.zip",
        "peft==0.22.0",
        "pillow==13.0.0",
        "pycolmap==4.2.1",
        "safetensors==0.8.0",
        "torch==2.16.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
    )
    .env(
        {
            # A repeatable training stops with an error without this one.
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            # Stage 2 at 768 px fills 40 of the 42 GB of an A100, so none may be lost.
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("models", "shared")
    .add_local_file(SCENE_LIST, "/root/data/test-scenes.json")
)

with image.imports():
    from huggingface_hub import hf_hub_download, snapshot_download

    from models.fill_and_repair import (
        check_measuring,
        check_training,
        first_look,
        first_steps,
        made_up,
        speed,
        train,
    )
    from models.fill_and_repair.pairs import write_pairs


@app.function(image=image, volumes={str(FILES): files})
@paid
def download_weights() -> None:
    """Puts the published weights on our volume. Nothing is read from pickled files."""
    parts = ["model_index.json", "scheduler/*", "transformer/*", "vae/*"]
    for variant, klein in KLEIN.items():
        # Both repos hold the same text encoder, one copy is enough.
        texts = ["text_encoder/*", "tokenizer/*"] if variant == "4-step" else []
        snapshot_download(
            klein.repo,
            revision=klein.revision,
            allow_patterns=parts + texts,
            local_dir=WEIGHTS / variant,
        )
    snapshot_download(
        "black-forest-labs/FLUX.2-small-decoder",
        revision="a3efc24f613ef42d9428af62fdbd6f5fd8856c4a",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
        local_dir=WEIGHTS / "small-decoder",
    )
    for repo, revision, name in (
        ("vivym/lpips", "270571f1fb2a2c4c5f920cec96cd87838c345982", "vgg_lpips_linear"),
        ("timm/vgg16.tv_in1k", "b8d8aa2dd860af9233c8c67385a8097fd6c35d3f", "model"),
    ):
        hf_hub_download(
            repo,
            f"{name}.safetensors",
            revision=revision,
            local_dir=WEIGHTS / "lpips",
        )
    files.commit()
    for path in sorted(WEIGHTS.rglob("*.safetensors")):
        print(f"{path.stat().st_size / 1e6:8.0f} MB  {path.relative_to(WEIGHTS)}")


@app.function(
    image=image,
    volumes={
        str(FILES): files,
        str(SCENES): scenes.with_mount_options(read_only=True, sub_path="blendedmvs"),
    },
)
@paid
def make_examples() -> None:
    """Makes ten pairs per job from real photos. They only test the code."""
    for number, place in enumerate(made_up.PLACES):
        for pair in made_up.make_pairs(SCENES / place, number):
            write_pairs(MADE_UP / pair.job / pair.source / pair.scene, [pair])
    files.commit()


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_measuring_check() -> int:
    return check_measuring.check_measuring(MADE_UP)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_speed_test(usd_per_second: float) -> None:
    speed.measure_speed(WEIGHTS, MADE_UP, usd_per_second)
    files.commit()


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_first_look() -> dict[str, bytes]:
    return first_look.look(WEIGHTS, MADE_UP)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_step_check() -> int:
    return check_training.check_step(WEIGHTS, MADE_UP)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_resume_check(started: str) -> int:
    return check_training.check_resume(
        WEIGHTS, MADE_UP, RUNS / f"check-resume-{started}", files
    )


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_overfit(run: str) -> tuple[int, dict[str, bytes]]:
    return check_training.check_overfit(WEIGHTS, MADE_UP, RUNS / run, files)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_saved_check(trained: str) -> int:
    return check_training.check_saved(WEIGHTS, MADE_UP, trained)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_first_steps(run: str, usd_per_second: float) -> None:
    first_steps.measure_first_steps(WEIGHTS, MADE_UP, RUNS / run, files, usd_per_second)


@app.function(image=image, volumes={str(FILES): files})
@paid
def run_training(run: str, pairs: str, samples: int) -> str:
    draws = train.plan_draws()[:samples]
    return train.train(RUNS / run, draws, PAIRS / pairs, WEIGHTS, files)
