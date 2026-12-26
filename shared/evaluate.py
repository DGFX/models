import argparse
import json
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import modal
import numpy as np

from shared.evaluation import (
    Evaluation,
    EvaluationError,
    Result,
    View,
    model_card_table,
    neighbour_of,
    read_evaluation,
    report,
    results_to_show,
)
from shared.modal_jobs import Job, paid, run_job

VIEWS_PER_SHEET = 3
LPIPS_WEIGHTS = {
    "alex": "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    "vgg": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
}
PACKAGES = "/usr/local/lib/python3.13/site-packages"
WEIGHT_FILES = {
    f"{PACKAGES}/{folder}/{network}.pth": checksum
    for folder in ("lpips/weights/v0.1", "torchmetrics/functional/image/lpips_models")
    for network, checksum in LPIPS_WEIGHTS.items()
}
DREAMSIM_COMMIT = "db4d16c6948314e36e2e62f0bae2ee23bc974bf3"
# DreamSim makes its own folder the hub of torch for every network after it. So its
# files lie in the hub that the others use already.
HUB = "/root/.cache/torch/hub"
DINO_COMMIT = "7c446df5b9f45747937fb0d72314eb9f7b66930a"
# The package takes the code of DINO from its main branch. A folder with this name
# stops that, so only the pinned commit ever runs.
DINO_FOLDER = "facebookresearch_dino_main"
DREAMSIM_DOWNLOADS = {
    "ensemble.zip": (
        (
            "https://github.com/ssundaram21/dreamsim/releases/download/"
            "v0.2.0-checkpoints/dreamsim_ensemble_checkpoint.zip"
        ),
        "7455248e4e125ef76c316cd5c24f3d84329475876a0feed4fdc00fcd498747e4",
    ),
    "dino.zip": (
        f"https://github.com/facebookresearch/dino/archive/{DINO_COMMIT}.zip",
        "",
    ),
    "checkpoints/dino_vitbase16_pretrain.pth": (
        (
            "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/"
            "dino_vitbase16_pretrain.pth"
        ),
        "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e",
    ),
}


def with_picture_metrics(image: modal.Image) -> modal.Image:
    """Adds what `PictureMetrics` needs to an image that has PyTorch."""
    return image.uv_pip_install("torchmetrics==1.9.0", "lpips==0.1.4").run_commands(
        *(
            f"echo '{checksum}  {path}' | sha256sum --check"
            for path, checksum in WEIGHT_FILES.items()
        ),
        'python -c "import torch; '
        "[torch.save(torch.load(path, 'cpu', weights_only=False), path) "
        f'for path in {list(WEIGHT_FILES)}]"',
        "python -c \"import lpips; [lpips.LPIPS(net=n) for n in ('alex', 'vgg')]\"",
    )


packages = (
    with_picture_metrics(
        modal.Image.debian_slim(python_version="3.13").uv_pip_install(
            "torch==2.16.0",
            "torchvision==0.29.2",
            "pillow==13.0.0",
            "numpy==2.5.5",
        )
    )
    .uv_pip_install(
        f"dreamsim @ https://github.com/ssundaram21/dreamsim/archive/{DREAMSIM_COMMIT}.zip",
        "accelerate==1.16.0",
        "open-clip-torch==4.3.0",
        "peft==0.22.0",
        "timm==1.0.32",
        "transformers==5.27.1",
    )
    .run_commands(
        'python -c "import torch; '
        "path = torch.hub.get_dir() + '/checkpoints/vgg16-397923af.pth'; "
        'torch.save(torch.load(path, weights_only=False), path)"',
        *(
            'python -c "import torch; torch.hub.download_url_to_file('
            f"'{url}', '{HUB}/{name}', '{checksum}')\""
            for name, (url, checksum) in DREAMSIM_DOWNLOADS.items()
        ),
        f"cd {HUB} && python -m zipfile -e ensemble.zip . "
        f"&& python -m zipfile -e dino.zip . && mv dino-{DINO_COMMIT} {DINO_FOLDER} "
        "&& rm ensemble.zip dino.zip",
    )
    .env({"TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1"})
    .run_commands(
        'python -c "from dreamsim import dreamsim; '
        f"dreamsim(device='cpu', cache_dir='{HUB}')\""
    )
)
image = packages.add_local_python_source("shared")
with image.imports():
    import torch

    from shared.evaluation_metrics import EvaluationMetrics
    from shared.pictures import (
        PictureError,
        SheetRow,
        draw_sheet,
        read_depth,
        read_mask,
        read_picture,
        refuse_other_size,
    )


class Pictures:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.picture = lru_cache(maxsize=32)(lambda name: read_picture(folder / name))
        self.depth = lru_cache(maxsize=32)(lambda name: read_depth(folder / name))

    def refuse_broken_test_set(self, view: View) -> None:
        try:
            if view.input is not None:
                self.picture(view.input)
            if view.truth is not None:
                truth = self.picture(view.truth)
                refuse_other_size(truth, view.camera_size, view.truth)
            if view.mask is not None:
                mask = read_mask(self.folder / view.mask)
                refuse_other_size(mask, self.size(view), view.mask)
        except PictureError as error:
            raise EvaluationError(
                f"{view.label}: {error}. The truth, the input and the mask belong to "
                "the test set, so nothing was measured."
            ) from error

    def truth(self, view: View) -> np.ndarray | None:
        return None if view.truth is None else self.picture(view.truth)

    def mask(self, view: View) -> np.ndarray | None:
        return None if view.mask is None else read_mask(self.folder / view.mask)

    def size(self, view: View) -> tuple[int, int] | None:
        truth = self.truth(view)
        if truth is not None:
            return truth.shape[1], truth.shape[0]
        return view.camera_size

    def drawn_by(self, method: str, view: View) -> tuple[np.ndarray, np.ndarray | None]:
        name = view.pictures.get(method)
        if name is None:
            raise PictureError("no picture was made")
        picture = self.picture(name)
        refuse_other_size(picture, self.size(view), name)
        depth_name = view.depths.get(method)
        if depth_name is None:
            return picture, None
        depth = self.depth(depth_name)
        if depth.shape != picture.shape[:2]:
            raise PictureError(f"{depth_name} has another size than the picture")
        return picture, depth


def agreement_scores(
    metrics: "EvaluationMetrics",
    pictures: Pictures,
    method: str,
    view: View,
    neighbour: View | None,
) -> dict[str, float]:
    if neighbour is None or view.camera is None or neighbour.camera is None:
        return {}
    picture, depth = pictures.drawn_by(method, view)
    try:
        neighbour_picture, neighbour_depth = pictures.drawn_by(method, neighbour)
    except PictureError:
        return {}
    if depth is None or neighbour_depth is None:
        return {}
    return metrics.agreement(
        metrics.drawn(picture, depth, view.camera),
        metrics.drawn(neighbour_picture, neighbour_depth, neighbour.camera),
    )


def measure_view(
    metrics: "EvaluationMetrics", pictures: Pictures, evaluation: Evaluation, view: View
) -> Result:
    neighbour = neighbour_of(view, evaluation.views)
    result = Result(view, None if neighbour is None else neighbour.label)
    truth, mask = pictures.truth(view), pictures.mask(view)
    for method in evaluation.methods:
        try:
            picture, _ = pictures.drawn_by(method, view)
        except PictureError as error:
            result.failures[method] = str(error)
            continue
        scores = agreement_scores(metrics, pictures, method, view, neighbour)
        if truth is not None:
            scores |= metrics.compare(picture, truth)
            if mask is not None:
                scores |= metrics.compare_inside(picture, truth, mask)
        result.scores[method] = scores
    return result


def sheet_row(pictures: Pictures, evaluation: Evaluation, result: Result) -> "SheetRow":
    view = result.view
    tiles: list[np.ndarray | str] = []
    captions = [view.label]
    if any(other.input for other in evaluation.views):
        tiles.append(pictures.picture(view.input) if view.input else "no input")
    for method in ("ours", "baseline"):
        if method not in evaluation.methods:
            continue
        scores = result.scores.get(method, {})
        tiles.append(result.failures.get(method) or pictures.drawn_by(method, view)[0])
        captions += [
            f"{method} {scores[metric]:.2f} dB{place}"
            for metric, place in (("psnr", ""), ("psnr_in_mask", " in the mask"))
            if metric in scores
        ]
    truth = pictures.truth(view)
    tiles.append("no truth" if truth is None else truth)
    return SheetRow("   ".join(captions), tuple(tiles), pictures.mask(view))


def draw_sheets(
    pictures: Pictures, evaluation: Evaluation, results: list[Result]
) -> dict[str, bytes]:
    columns = [
        *(["Input"] if any(view.input for view in evaluation.views) else []),
        "Ours",
        *(["Baseline"] if "baseline" in evaluation.methods else []),
        "Truth",
    ]
    sheets = {}
    for distance in ("near", "far"):
        shown = results_to_show(
            result for result in results if result.view.distance == distance
        )
        place = "near" if distance == "near" else "far from"
        for start in range(0, len(shown), VIEWS_PER_SHEET):
            number = start // VIEWS_PER_SHEET + 1
            sheets[f"sheet-{distance}-{number}.jpg"] = draw_sheet(
                f"Views {place} the input, "
                f"{'worst first' if number == 1 else 'the worst of each other scene, then more'}. "
                f"{evaluation.credit}",
                columns,
                [
                    sheet_row(pictures, evaluation, result)
                    for result in shown[start : start + VIEWS_PER_SHEET]
                ],
            )
    return sheets


def measure(folder: Path, metrics: "EvaluationMetrics") -> dict[str, bytes]:
    evaluation = read_evaluation((folder / "evaluation.json").read_bytes())
    pictures = Pictures(folder)
    for view in evaluation.views:
        pictures.refuse_broken_test_set(view)
    results = [
        measure_view(metrics, pictures, evaluation, view) for view in evaluation.views
    ]
    versions = {
        name: version(name) for name in ("torch", "torchmetrics", "lpips", "dreamsim")
    }
    result = report(evaluation, results, versions)
    return {
        "result.json": json.dumps(result, indent=1, allow_nan=False).encode(),
        "table.md": model_card_table(result).encode(),
        **draw_sheets(pictures, evaluation, results),
    }


@paid
def measure_on_volume(folder: str) -> dict[str, bytes] | str:
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return measure(Path("/pictures") / folder, EvaluationMetrics(device))
    except EvaluationError as error:
        return str(error)


def evaluate(volume_name: str, folder: str, output: Path) -> None:
    if (output / "result.json").exists():
        raise EvaluationError(
            f"{output} already holds a result. Name a new folder or remove it first."
        )
    volume = modal.Volume.from_name(volume_name)
    try:
        data = b"".join(volume.read_file(f"{folder}/evaluation.json"))
    except (modal.exception.NotFoundError, FileNotFoundError) as error:
        raise EvaluationError(
            f"There is no {folder}/evaluation.json on the volume {volume_name}."
        ) from error
    evaluation = read_evaluation(data)
    pictures = len(evaluation.views) * len(evaluation.methods)
    minutes = 1 + pictures / 30
    app = modal.App()
    function = app.function(
        image=image,
        volumes={"/pictures": volume.with_mount_options(read_only=True)},
    )(measure_on_volume)
    job = Job(
        name="evaluate",
        work=evaluation.work,
        note=f"measures {pictures} pictures",
        gpu="T4",
        expected_minutes=minutes,
        max_minutes=5 + 3 * minutes,
    )
    (files,) = run_job(job, function, [(folder,)])
    if isinstance(files, str):
        raise EvaluationError(files)
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    print(f"\n{files['table.md'].decode()}\n{len(files)} files are in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measures the pictures of a model and writes result.json, "
        "table.md and picture sheets. shared/README.md says what goes in."
    )
    parser.add_argument("volume", help="the Modal volume with the pictures")
    parser.add_argument("folder", help="the folder on it that holds evaluation.json")
    parser.add_argument("output", type=Path, help="the local folder for the result")
    options = parser.parse_args()
    try:
        evaluate(options.volume, options.folder, options.output)
    except EvaluationError as error:
        sys.exit(str(error))
