import io
import json
import sys
import tempfile
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import modal
import numpy as np

from shared.cameras import Camera, Photo, Reconstruction, pinhole_cameras, read_colmap
from shared.checks import Checks
from shared.evaluate import DREAMSIM_COMMIT, evaluate, measure, packages
from shared.evaluation import (
    Evaluation,
    EvaluationError,
    Method,
    View,
    read_evaluation,
    write_evaluation,
)
from shared.modal_jobs import Job, paid, run_job
from shared.spend import PROJECT

PHOTOS = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
VOLUME = f"{PROJECT}-check-evaluation"
METHODS = {
    "start": Method("Untrained start: the input photo", None),
    "baseline": Method("Baseline: the input photo moved with one depth", "stand-in"),
    "ours": Method("Ours: the input photo moved with COLMAP's points", "stand-in"),
}
BY_HAND = -20 * np.log10(51 / 255)
DREAMSIM_EXAMPLE = {
    "ref_1": "b694282ab12110455ccf23650aa745048ffdaf3f80c15ede95cf11528b7741d1",
    "img_a_1": "1f2ec9cb3cc239c8b37ac8f47508b09a043664ca311559f03295c6ff76bdbadd",
    "img_b_1": "963392f8698a2defc04cf7d4aaacbce41a63ebaea03c69f0979ff1f2ed8982b0",
}
# https://github.com/ssundaram21/dreamsim#quickstart-perceptual-similarity-metric
DREAMSIM_PUBLISHED = {"img_a_1": 0.4453, "img_b_1": 0.2756}

app = modal.App()
check_image = packages.uv_pip_install(
    "remotezip==0.12.6", "scikit-image==0.26.0", "scipy==1.18.1"
).add_local_python_source("shared")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
with check_image.imports():
    import skimage
    import torch
    from PIL import Image
    from remotezip import RemoteZip
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.ndimage import gaussian_filter, map_coordinates
    from skimage.metrics import structural_similarity
    from torchmetrics.functional.image.lpips import _LPIPS
    from torchmetrics.image import (
        LearnedPerceptualImagePatchSimilarity,
        PeakSignalNoiseRatio,
        StructuralSimilarityIndexMeasure,
    )

    from shared.evaluation_metrics import EvaluationMetrics
    from shared.pictures import read_picture


def tensor_of(picture: np.ndarray) -> "torch.Tensor":
    return torch.tensor(picture).permute(2, 0, 1)[None].float() / 255


def scores_of_gsplat(picture: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    metrics = {
        "psnr": PeakSignalNoiseRatio(data_range=1.0),
        "ssim": StructuralSimilarityIndexMeasure(data_range=1.0),
        "lpips_alex": LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ),
        "lpips_vgg": LearnedPerceptualImagePatchSimilarity(
            net_type="vgg", normalize=False
        ),
    }
    with torch.inference_mode():
        return {
            name: metric(tensor_of(picture), tensor_of(truth)).item()
            for name, metric in metrics.items()
        }


def largest_gap(ours: dict[str, float], theirs: dict[str, float]) -> float:
    return max(abs(ours[name] - value) for name, value in theirs.items())


def check_whole_pictures(
    checks: Checks, metrics: "EvaluationMetrics", picture: np.ndarray, truth: np.ndarray
) -> None:
    ours, theirs = metrics.compare(picture, truth), scores_of_gsplat(picture, truth)
    checks.expect(
        largest_gap(ours, theirs) < 1e-4,
        "PSNR, SSIM and both LPIPS equal torchmetrics, set up as gsplat's trainer "
        f"does it: off by at most {largest_gap(ours, theirs):.0e} in "
        + ", ".join(f"{name} {value:.4f}" for name, value in ours.items()),
    )
    equal = metrics.compare(truth, truth)
    checks.expect(
        largest_gap(
            equal,
            {"psnr": 100, "ssim": 1, "lpips_alex": 0, "lpips_vgg": 0, "dreamsim": 0},
        )
        < 1e-6,
        "a picture compared with itself gives 100 dB, SSIM 1, LPIPS 0 and DreamSim 0",
    )


def check_dreamsim_example(
    checks: Checks, metrics: "EvaluationMetrics", folder: Path
) -> None:
    pictures = {}
    for name, checksum in DREAMSIM_EXAMPLE.items():
        path = folder / f"{name}.png"
        torch.hub.download_url_to_file(
            "https://raw.githubusercontent.com/ssundaram21/dreamsim/"
            f"{DREAMSIM_COMMIT}/images/{name}.png",
            str(path),
            checksum,
            progress=False,
        )
        pictures[name] = read_picture(path)
    ours = {
        name: metrics.compare(pictures[name], pictures["ref_1"])["dreamsim"]
        for name in DREAMSIM_PUBLISHED
    }
    checks.expect(
        largest_gap(ours, DREAMSIM_PUBLISHED) < 1e-4,
        "DreamSim of the example of its authors is "
        + " and ".join(f"{value:.5f}" for value in ours.values())
        + ", they publish "
        + " and ".join(f"{value:.4f}" for value in DREAMSIM_PUBLISHED.values()),
    )


def check_masks(
    checks: Checks, metrics: "EvaluationMetrics", picture: np.ndarray, truth: np.ndarray
) -> None:
    mask = np.zeros(truth.shape[:2], bool)
    mask[100:260, 180:400] = True
    ours = metrics.compare_inside(picture, truth, mask)

    patched = np.where(mask[..., None], picture, truth)
    _, similarity = structural_similarity(
        patched / 255,
        truth / 255,
        data_range=1,
        channel_axis=2,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        full=True,
    )
    theirs = float(similarity[mask].mean())
    checks.expect(
        abs(ours["ssim_in_mask"] - theirs) < 1e-4,
        f"SSIM in a mask is {ours['ssim_in_mask']:.5f}, scikit-image says {theirs:.5f}",
    )
    for network in ("alex", "vgg"):
        distances = _LPIPS(net=network, spatial=True)(
            tensor_of(patched), tensor_of(truth), normalize=network == "alex"
        )
        theirs = distances[0, 0].numpy()[mask].mean()
        checks.expect(
            abs(ours[f"lpips_{network}_in_mask"] - theirs) < 1e-4,
            f"LPIPS {network} in a mask is {ours[f'lpips_{network}_in_mask']:.5f}, "
            f"the network of torchmetrics says {theirs:.5f}",
        )

    around = slice(68, 292), slice(178, 402)
    theirs = metrics.compare(patched[around], truth[around])["dreamsim"]
    checks.expect(
        abs(ours["dreamsim_in_mask"] - theirs) < 1e-6,
        f"DreamSim in a mask is {ours['dreamsim_in_mask']:.5f}, the square of 224 "
        f"pixels around the mask, cut out by hand, gives {theirs:.5f}",
    )

    noise = np.random.default_rng(1).integers(0, 256, truth.shape, np.uint8)
    elsewhere = np.where(mask[..., None], picture, noise)
    checks.expect(
        metrics.compare_inside(elsewhere, truth, mask) == ours,
        "noise everywhere outside the mask changes none of the five numbers",
    )

    grey = np.full_like(truth, 100)
    lighter = grey + np.where(mask, 51, 102).astype(np.uint8)[..., None]
    inside = metrics.compare_inside(lighter, grey, mask)["psnr_in_mask"]
    whole = metrics.compare(lighter, grey)["psnr"]
    share = mask.mean()
    whole_by_hand = -10 * np.log10(share * 0.2**2 + (1 - share) * 0.4**2)
    checks.expect(
        abs(inside - BY_HAND) < 1e-4 and abs(whole - whole_by_hand) < 1e-4,
        f"51 of 255 too light in the mask and 102 outside: {inside:.4f} dB in the "
        f"mask and {whole:.4f} dB in all, by hand {BY_HAND:.4f} and "
        f"{whole_by_hand:.4f}",
    )

    everywhere = metrics.compare_inside(picture, truth, np.ones_like(mask))
    whole_scores = metrics.compare(picture, truth)
    gaps = {
        name: abs(everywhere[f"{name}_in_mask"] - value)
        for name, value in whole_scores.items()
    }
    checks.expect(
        max(gaps["psnr"], gaps["ssim"], gaps["dreamsim"]) < 1e-5
        and max(gaps["lpips_alex"], gaps["lpips_vgg"]) < 0.01,
        "a mask over the whole picture gives the PSNR, SSIM and DreamSim of the whole "
        f"picture, and LPIPS within {max(gaps['lpips_alex'], gaps['lpips_vgg']):.4f}, "
        "because its maps are stretched to the size of the picture first",
    )


def camera_at(position: tuple[float, float, float], turn: float) -> Camera:
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = [
        [np.cos(turn), 0, -np.sin(turn)],
        [0, 1, 0],
        [np.sin(turn), 0, np.cos(turn)],
    ]
    world_to_camera[:3, 3] = -world_to_camera[:3, :3] @ position
    return Camera("", 320, 240, (300.0, 300.0), (160.0, 120.0), world_to_camera)


def ball_from_inside(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    row, column = np.mgrid[0 : camera.height, 0 : camera.width] + 0.5
    rays = np.stack(
        [
            (column - camera.centre[0]) / camera.focal[0],
            (row - camera.centre[1]) / camera.focal[1],
            np.ones_like(row),
        ],
        axis=-1,
    )
    directions = rays @ camera.world_to_camera[:3, :3]
    square = (directions**2).sum(-1)
    middle = directions @ camera.position
    rest = camera.position @ camera.position - 5**2
    depth = (-middle + np.sqrt(middle**2 - square * rest)) / square
    points = camera.position + directions * depth[..., None]
    colours = 0.5 + 0.4 * np.sin(points * [2, 3, 4] + points[..., [1, 2, 0]])
    return np.round(colours * 255).astype(np.uint8), depth


def check_agreement(
    checks: Checks, metrics: "EvaluationMetrics", picture: np.ndarray
) -> None:
    height, width = 240, 320
    first, second = camera_at((0, 0, 0), 0), camera_at((0.2, 0, 0), 0)
    wall = np.full((height, width), 3.0)
    seen = picture[:height, :width]
    moved = picture[:height, 20 : width + 20]

    def agreement(other: np.ndarray, depth: np.ndarray) -> dict[str, float]:
        return metrics.agreement(
            metrics.drawn(seen, wall, first), metrics.drawn(other, depth, second)
        )

    share = (width - 20) / width
    checks.expect(
        largest_gap(
            agreement(moved, wall),
            {
                "agreement_psnr": 100,
                "agreement_share": share,
                "agreement_conflicts": 0,
            },
        )
        < 1e-6,
        "a flat wall seen from 0.2 further right moves by 20 of 320 pixels: "
        f"{share:.2%} are seen twice, with equal colours and no conflict",
    )
    grey = np.full_like(moved, 100)
    lighter = metrics.agreement(
        metrics.drawn(grey, wall, first), metrics.drawn(grey + 51, wall, second)
    )["agreement_psnr"]
    checks.expect(
        abs(lighter - BY_HAND) < 1e-4,
        f"a neighbour that is 51 of 255 lighter agrees with {lighter:.4f} dB, "
        f"by hand {BY_HAND:.4f}",
    )
    farther = agreement(moved, wall * 1.1)
    checks.expect(
        farther == {"agreement_share": 0, "agreement_conflicts": 1},
        "a neighbour that sees the wall 10 % farther away conflicts everywhere",
    )
    half_covered = wall.copy()
    half_covered[:120] = 1.5
    covered = agreement(moved, half_covered)
    checks.expect(
        largest_gap(covered, {"agreement_share": share / 2, "agreement_conflicts": 0})
        < 0.005,
        "something in front of half of the wall hides that half and is no conflict: "
        f"{covered['agreement_share']:.2%} are seen twice",
    )

    cameras = camera_at((0.5, 0.2, -1), 0.1), camera_at((-0.6, -0.3, -0.5), -0.25)
    views = [metrics.drawn(*ball_from_inside(camera), camera) for camera in cameras]
    ball = metrics.agreement(*views)
    wrong = cameras[1].world_to_camera.copy()
    wrong[:3, :3] = wrong[:3, :3].T
    turned = metrics.agreement(
        views[0], views[1]._replace(camera=replace(cameras[1], world_to_camera=wrong))
    )
    checks.expect(
        ball["agreement_psnr"] > 45
        and ball["agreement_conflicts"] == 0
        and turned["agreement_psnr"] < 15,
        "two turned cameras inside a painted ball, with depth computed by formula, "
        f"agree with {ball['agreement_psnr']:.1f} dB and "
        f"{ball['agreement_conflicts']:.0%} conflicts. With one rotation the wrong "
        f"way round it is {turned['agreement_psnr']:.1f} dB",
    )


def save_picture(path: Path, picture: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture).save(path, compress_level=1)


def small_test_set(folder: Path) -> Evaluation:
    grey = np.full((64, 96, 3), 100, np.uint8)
    save_picture(folder / "truth.png", grey)
    save_picture(folder / "off-by-51.png", grey + 51)
    save_picture(folder / "off-by-102.png", grey + 102)
    save_picture(folder / "small.png", grey[:40])
    save_picture(folder / "small-mask.png", np.full((40, 96), 255, np.uint8))
    save_picture(folder / "empty-mask.png", np.zeros((64, 96), np.uint8))
    save_picture(
        folder / "see-through.png", np.dstack([grey, np.full((64, 96), 9, np.uint8)])
    )
    whole = (folder / "truth.png").read_bytes()
    (folder / "cut-off.png").write_bytes(whole[: len(whole) // 2])
    (folder / "text.png").write_text("not a picture")

    def view(scene: str, name: str, ours: str, baseline: str | None) -> View:
        pictures = {"ours": ours, "baseline": baseline}
        return View(scene, name, "near", "truth.png", pictures)

    return Evaluation(
        "shared base",
        "made by hand",
        "Drawn by check-evaluation",
        {"ours": Method("Ours", "none"), "baseline": Method("Baseline", None)},
        (
            view("a", "1", "off-by-51.png", "off-by-102.png"),
            view("a", "2", "off-by-102.png", "off-by-102.png"),
            view("b", "1", "off-by-51.png", "off-by-51.png"),
            view("b", "2", "off-by-51.png", "small.png"),
            view("b", "3", "off-by-51.png", "cut-off.png"),
            view("b", "4", "off-by-51.png", "text.png"),
            view("b", "5", "off-by-51.png", "see-through.png"),
            view("b", "6", "off-by-51.png", "absent.png"),
            view("b", "7", "off-by-51.png", None),
        ),
    )


def check_means(checks: Checks, metrics: "EvaluationMetrics", folder: Path) -> None:
    evaluation = small_test_set(folder)
    (folder / "evaluation.json").write_bytes(write_evaluation(evaluation))
    result = json.loads(measure(folder, metrics)["result.json"])
    group = result["groups"]["near"]
    twice_as_far = BY_HAND - 20 * np.log10(2)
    ours_by_hand = ((BY_HAND + twice_as_far) / 2 + BY_HAND) / 2
    baseline_by_hand = (twice_as_far + BY_HAND) / 2
    ours, baseline = (group["means"][name]["psnr"] for name in ("ours", "baseline"))
    checks.expect(
        abs(ours - ours_by_hand) < 1e-4
        and abs(baseline - baseline_by_hand) < 1e-4
        and group["counted"]["psnr"] == {"views": 3, "scenes": 2},
        f"means over two scenes are {ours:.4f} and {baseline:.4f} dB, by hand "
        f"{ours_by_hand:.4f} and {baseline_by_hand:.4f}. They count the 3 of 9 views "
        "where both methods made a picture",
    )
    failures = result["methods"]["baseline"]["failures"]
    checks.expect(
        [failure["view"] for failure in failures]
        == [f"b / {number}" for number in range(2, 8)]
        and result["methods"]["ours"]["failures"] == [],
        "six unusable pictures are six failures: "
        + "; ".join(failure["reason"] for failure in failures),
    )
    checks.expect(
        result["worst_first"][0] == "a / 2", "the view that is off by most comes first"
    )


def check_broken_test_sets(
    checks: Checks, metrics: "EvaluationMetrics", folder: Path
) -> None:
    evaluation = small_test_set(folder)
    first = evaluation.views[0]
    whole = json.loads(write_evaluation(evaluation))
    without_truth = json.loads(write_evaluation(evaluation))
    del without_truth["views"][0]["truth"]

    def with_first(**changes: str) -> bytes:
        return write_evaluation(replace(evaluation, views=(replace(first, **changes),)))

    cases: dict[str, bytes] = {
        "a view without a truth": json.dumps(without_truth).encode(),
        "a truth that is not there": with_first(truth="absent.png"),
        "a truth that is broken": with_first(truth="cut-off.png"),
        "a mask of another size": with_first(mask="small-mask.png"),
        "a mask without a pixel": with_first(mask="empty-mask.png"),
        "an unknown distance": with_first(distance="close"),
        "the same view twice": write_evaluation(
            replace(evaluation, views=(first, first))
        ),
        "no views": json.dumps({**whole, "views": []}).encode(),
        "no method of ours": json.dumps({**whole, "methods": {}}).encode(),
        "a cut-off file": write_evaluation(evaluation)[:-9],
    }
    for name, content in cases.items():
        (folder / "evaluation.json").write_bytes(content)
        try:
            measure(folder, metrics)
            sentence = "NOT REFUSED"
        except EvaluationError as error:
            sentence = str(error)
        checks.expect(
            sentence != "NOT REFUSED" and "\n" not in sentence, f"{name}: {sentence}"
        )


def check_metrics() -> int:
    checks = Checks()
    metrics = EvaluationMetrics("cpu")
    truth = skimage.data.astronaut()
    noise = np.random.default_rng(1).normal(0, 6, truth.shape)
    picture = gaussian_filter(truth.astype(float), (2, 2, 0)) + noise
    picture = np.clip(picture, 0, 255).astype(np.uint8)
    check_whole_pictures(checks, metrics, picture, truth)
    check_masks(checks, metrics, picture, truth)
    check_agreement(checks, metrics, truth)
    with tempfile.TemporaryDirectory() as name:
        check_dreamsim_example(checks, metrics, Path(name))
        check_means(checks, metrics, Path(name))
        check_broken_test_sets(checks, metrics, Path(name))
    return checks.failed


def depth_from_points(
    scene: Reconstruction, photo: Photo, camera: Camera, scale: float
) -> np.ndarray:
    seen = photo.features[photo.features["point"] >= 0]
    order = np.argsort(scene.points["id"])
    found = order[np.searchsorted(scene.points["id"], seen["point"], sorter=order)]
    positions = scene.points["position"][found]
    depth = positions @ camera.world_to_camera[2, :3] + camera.world_to_camera[2, 3]
    places = np.stack([seen["y"], seen["x"]], axis=1) * scale
    row, column = np.mgrid[0 : camera.height, 0 : camera.width] + 0.5
    dense = LinearNDInterpolator(places, depth)(row, column)
    return np.where(
        np.isnan(dense), NearestNDInterpolator(places, depth)(row, column), dense
    )


def moved_photo(
    photo: np.ndarray, source: Camera, target: Camera, depth: np.ndarray
) -> np.ndarray:
    row, column = np.mgrid[0 : target.height, 0 : target.width] + 0.5
    points = np.stack(
        [
            (column - target.centre[0]) / target.focal[0] * depth,
            (row - target.centre[1]) / target.focal[1] * depth,
            depth,
            np.ones_like(depth),
        ]
    )
    x, y, z, _ = np.einsum(
        "ij,jhw->ihw",
        source.world_to_camera @ np.linalg.inv(target.world_to_camera),
        points,
    )
    places = [
        y / z * source.focal[1] + source.centre[1] - 0.5,
        x / z * source.focal[0] + source.centre[0] - 0.5,
    ]
    return np.stack(
        [
            map_coordinates(photo[..., channel], places, order=1, mode="nearest")
            for channel in range(3)
        ],
        axis=-1,
    )


def draw_stand_in(
    scene_name: str, pictures: str, folder: str
) -> tuple[list[View], dict[str, float]]:
    root = Path("/pictures") / folder
    with tempfile.TemporaryDirectory() as name, RemoteZip(PHOTOS) as archive:
        for file in ("cameras.bin", "images.bin", "points3D.bin"):
            archive.extract(f"{scene_name}/sparse/0/{file}", name)
        scene = read_colmap(Path(name) / scene_name / "sparse/0")
        cameras = pinhole_cameras(scene)
        source_name = sorted(cameras)[len(cameras) // 3]
        source = cameras[source_name]
        facing = [
            camera
            for camera in cameras.values()
            if camera.name != source_name
            and camera.world_to_camera[2, :3] @ source.world_to_camera[2, :3] > 0.5
        ]
        facing.sort(
            key=lambda camera: np.linalg.norm(camera.position - source.position)
        )
        targets = [*facing[:4], *facing[16:20]]
        for camera in (source, *targets):
            target = root / scene_name / camera.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(f"{scene_name}/{pictures}/{camera.name}"))

    photos = {photo.name: photo for photo in scene.photos.values()}
    input_photo = read_picture(root / scene_name / source_name)
    height, width = input_photo.shape[:2]
    scale = width / source.width
    small_source = source.resized(width, height)
    views = []
    for number, target in enumerate(targets):
        camera = target.resized(width, height)
        depth = depth_from_points(scene, photos[target.name], camera, scale)
        place = f"{scene_name}/{Path(target.name).stem}"
        for method, method_depth in (
            ("ours", depth),
            ("baseline", np.full_like(depth, np.median(depth))),
        ):
            save_picture(
                root / f"{place}-{method}.png",
                moved_photo(input_photo, small_source, camera, method_depth),
            )
            np.save(root / f"{place}-{method}.npy", method_depth.astype(np.float32))
        row, column = np.mgrid[-1 : 1 : height * 1j, -1 : 1 : width * 1j]
        oval = ((row / 0.6) ** 2 + (column / 0.5) ** 2 < 1).astype(np.uint8) * 255
        save_picture(root / f"{place}-mask.png", oval)
        views.append(
            View(
                scene=scene_name,
                name=Path(target.name).stem,
                distance="near" if number < 4 else "far",
                truth=f"{scene_name}/{target.name}",
                pictures={
                    "ours": f"{place}-ours.png",
                    "baseline": f"{place}-baseline.png",
                    "start": f"{scene_name}/{source_name}",
                },
                depths={
                    "ours": f"{place}-ours.npy",
                    "baseline": f"{place}-baseline.npy",
                },
                input=f"{scene_name}/{source_name}",
                mask=f"{place}-mask.png" if scene_name == "counter" else None,
                camera=camera,
            )
        )
    first = views[0]
    reference = scores_of_gsplat(
        read_picture(root / f"{scene_name}/{first.name}-ours.png"),
        read_picture(root / str(first.truth)),
    )
    if scene_name == "garden":
        views = with_planted_failures(root, views)
    volume.commit()
    return views, reference


def with_planted_failures(root: Path, views: list[View]) -> list[View]:
    broken, small, absent, untrue = views[1], views[2], views[4], views[5]
    path = root / str(broken.pictures["ours"])
    path.write_bytes(path.read_bytes()[:100_000])
    path = root / str(small.pictures["baseline"])
    save_picture(path, read_picture(path)[::2, ::2])
    changed = {
        absent.label: replace(absent, pictures={**absent.pictures, "ours": None}),
        untrue.label: replace(untrue, truth=None),
    }
    return [changed.get(view.label, view) for view in views]


@app.function(image=check_image, volumes={"/pictures": volume})
@paid
def check_part(part: str, *arguments: str) -> int | tuple[list[View], dict[str, float]]:
    parts: dict[str, Callable] = {"metrics": check_metrics, "photos": draw_stand_in}
    return parts[part](*arguments)


def check_command(
    checks: Checks, folder: str, output: Path, references: dict[str, dict[str, float]]
) -> None:
    evaluate(VOLUME, folder, output)
    result = json.loads((output / "result.json").read_text())
    scores = {
        f"{view['scene']} / {view['name']}": view["scores"]["ours"]
        for view in result["views"]
        if "ours" in view["scores"]
    }
    for label, reference in references.items():
        gap = largest_gap(scores[label], reference)
        checks.expect(
            gap < 1e-3,
            f"{label}, a real photo, measured by the command on a GPU: off by at most "
            f"{gap:.0e} from torchmetrics as gsplat uses it, on a CPU",
        )
    failures = {
        method: [failure["reason"] for failure in result["methods"][method]["failures"]]
        for method in METHODS
    }
    checks.expect(
        [len(reasons) for reasons in failures.values()] == [0, 1, 2]
        and result["groups"]["far"]["views_without_truth"] == 1,
        f"the failures that were planted are in the result, and only they: {failures}",
    )
    sheets = sorted(output.glob("*.jpg"))
    largest = max(sheet.stat().st_size for sheet in sheets)
    checks.expect(
        len(sheets) == 4 and largest < 300_000,
        f"{len(sheets)} picture sheets, the largest has {largest / 1000:.0f} KB",
    )
    try:
        evaluate(VOLUME, folder, output)
        sentence = "NOT REFUSED"
    except EvaluationError as error:
        sentence = str(error)
    checks.expect("already holds a result" in sentence, sentence)


def main() -> None:
    folder = f"{datetime.now(UTC):%m%d-%H%M%S}"
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    job = Job(
        name="check-evaluation",
        work="shared base",
        note="metrics against outside truth, and a stand-in for a model on real photos",
        expected_minutes=3,
        max_minutes=10,
        cores=4,
        memory_gib=12,
        containers=3,
    )
    inputs = [
        ("metrics",),
        ("photos", "counter", "images_2", folder),
        ("photos", "garden", "images_4", folder),
    ]
    failed, *scenes = run_job(job, check_part, inputs)
    evaluation = Evaluation(
        work="shared base",
        held_out="every photo of the scene except the input photo",
        credit="Photos: Mip-NeRF 360 by Jonathan T. Barron and others, CC BY 4.0",
        methods=METHODS,
        views=tuple(view for views, _ in scenes for view in views),
    )
    data = write_evaluation(evaluation)
    checks = Checks()
    checks.expect(
        write_evaluation(read_evaluation(data)) == data,
        "evaluation.json keeps every value when it is read and written again",
    )
    with volume.batch_upload() as batch:
        batch.put_file(io.BytesIO(data), f"{folder}/evaluation.json")
    try:
        check_command(
            checks,
            folder,
            output,
            {views[0].label: reference for views, reference in scenes},
        )
    finally:
        volume.remove_file(folder, recursive=True)
    checks.expect(failed == 0, f"{failed} checks failed on Modal")
    checks.finish()
