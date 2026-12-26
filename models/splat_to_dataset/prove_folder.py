"""Proves that COLMAP and Nerfstudio open our folder and leave its cameras alone."""

import json
import sys
import time
from pathlib import Path

import modal
import numpy as np

from models.splat_to_dataset.nerfstudio_program import call, nerfstudio_image, train
from models.splat_to_dataset.on_modal import (
    COUNT,
    SCENES,
    WORK,
    image,
    own_volume,
    volumes,
)
from shared.cameras import read_colmap
from shared.checks import Checks
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply

SCENE = "tricycle"
SIZE = (1024, 768)
FIELD_OF_VIEW = 75
FEATURES = 2048
STEPS = 2000
TINY = 1e-4
FOLDER = WORK / "folders" / SCENES[SCENE].name
TRUTH = FOLDER.with_suffix(".npz")
FLIP = np.diag([1, -1, -1, 1])

app = modal.App()
colmap_image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("pycolmap==4.2.1", "numpy==2.5.5", "opencv-python-headless")
    .add_local_python_source("shared", "models")
)

with image.imports():
    import torch

    from models.splat_to_dataset.depth import look_through
    from models.splat_to_dataset.folder import pictures, write_folder
    from models.splat_to_dataset.points import points_from_depth
    from models.splat_to_dataset.timed import timed
    from shared.camera_picker.picker import pick_cameras

with colmap_image.imports():
    import cv2
    import pycolmap


@app.function(image=image, volumes=volumes)
@paid
def record() -> dict[str, float | str | dict[str, float]]:
    splat = read_ply(SCENES[SCENE] / "splat.ply")
    torch.cuda.reset_peak_memory_stats()
    picked, picking = timed({}, lambda: pick_cameras(splat, COUNT, SIZE, FIELD_OF_VIEW))
    picking_gb = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    _, writing = timed(
        {
            "drawing the layers": look_through,
            "turning them into pictures": pictures,
            "start points": points_from_depth,
        },
        lambda: write_folder(FOLDER, splat, picked),
    )
    np.savez(
        TRUTH, poses=np.stack([camera.world_to_camera for camera in picked.cameras])
    )
    own_volume.commit()
    return {
        "splats": len(splat),
        "seconds to pick": picking,
        "memory to pick in GB": round(picking_gb, 1),
        "seconds to write": writing,
        "memory to write in GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "report": (FOLDER / "report.json").read_text(),
    }


def depth_picture(path: Path) -> np.ndarray:
    picture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise FileNotFoundError(path)
    return picture


def depths_at(model: "pycolmap.Reconstruction") -> tuple[np.ndarray, np.ndarray]:
    """The depth of every point that COLMAP found, and our depth at the same pixel."""
    unit = json.loads((FOLDER / "report.json").read_text())["depth_unit"]
    theirs, ours = [], []
    for photo in model.images.values():
        depth = depth_picture(FOLDER / "depths" / photo.name)
        points = [point for point in photo.points2D if point.has_point3D()]
        for point in points:
            column, row = point.xy.astype(int)
            place = model.points3D[point.point3D_id].xyz
            theirs.append((photo.cam_from_world() * place)[2])
            ours.append(depth[row, column] * unit)
    return np.array(theirs), np.array(ours)


@app.function(image=colmap_image, volumes={str(WORK): own_volume})
@paid
def open_with_colmap() -> None:
    checks, truth = Checks(), np.load(TRUTH)["poses"]
    model = pycolmap.Reconstruction(FOLDER / "sparse" / "0")
    print(model.summary())
    photos = sorted(model.images.values(), key=lambda photo: photo.name)
    poses = np.stack([photo.cam_from_world().matrix() for photo in photos])
    moved = np.abs(poses - truth[:, :3]).max()
    checks.expect(len(photos) == len(truth), "COLMAP opens every photo")
    checks.expect(moved < TINY, f"the cameras differ by at most {moved:.1e}")
    error = model.compute_mean_reprojection_error()
    checks.expect(error < 0.01, f"our start points lie {error:.4f} pixels off")

    database, target = Path("/tmp/database.db"), Path("/tmp/found")
    target.mkdir()
    camera = next(iter(model.cameras.values()))
    pycolmap.extract_features(
        database,
        FOLDER / "images",
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options={
            "camera_model": "PINHOLE",
            "camera_params": ",".join(map(str, camera.params)),
        },
        extraction_options={"sift": {"max_num_features": FEATURES}},
    )
    pycolmap.match_exhaustive(database)
    found = pycolmap.triangulate_points(
        model, database, FOLDER / "images", target, refine_intrinsics=False
    )
    print(found.summary())
    error = found.compute_mean_reprojection_error()
    checks.expect(
        found.num_points3D() > 1000 and error < 1,
        f"COLMAP finds {found.num_points3D()} points of its own in our photos, "
        f"with our cameras they lie {error:.2f} pixels off",
    )
    theirs, ours = depths_at(found)
    known = ours > 0
    apart = np.abs(theirs[known] / ours[known] - 1)
    checks.expect(
        np.median(apart) < 0.01,
        f"their depth and ours differ by {np.median(apart):.2%} in the middle, "
        f"{np.quantile(apart, 0.9):.2%} at 90%, on {known.mean():.0%} of the points",
    )
    checks.finish()


def back(poses: np.ndarray, transform: np.ndarray, scale: float) -> np.ndarray:
    """Undoes what Nerfstudio did to the cameras."""
    whole = np.tile(np.eye(4), (len(poses), 1, 1))
    whole[:, :3] = poses
    whole[:, :3, 3] /= scale
    return np.linalg.inv(np.vstack([transform, [0, 0, 0, 1]])) @ whole


@app.function(image=nerfstudio_image, volumes={str(WORK): own_volume})
@paid
def open_with_nerfstudio() -> None:
    checks, truth = Checks(), np.load(TRUTH)["poses"]
    print(call("colmap", "model_analyzer", "--path", FOLDER / "sparse" / "0"))
    script = Path(__file__).with_name("nerfstudio_cameras.py")
    print(call("python3.10", script, FOLDER, "/tmp/loaded"))
    ours = np.stack([np.linalg.inv(pose) @ FLIP for pose in truth])
    names = [f"{number:04}.png" for number in range(1, len(ours) + 1)]
    points = read_colmap(FOLDER / "sparse" / "0").points["position"]
    for setting in ("still", "default"):
        loaded = np.load(f"/tmp/loaded/{setting}.npz")
        poses, scale = loaded["poses"], float(loaded["scale"])
        moved = np.abs(poses[:, :3, 3] - ours[:, :3, 3]).max()
        turned = np.abs(poses[:, :3, :3] - ours[:, :3, :3]).max()
        left = np.abs(back(poses, loaded["transform"], scale) - ours).max()
        print(
            f"{setting}: scale {scale:.4f}, cameras moved by up to {moved:.4f}, "
            f"turned by up to {turned:.1e}, after the way back {left:.1e} is left"
        )
        checks.expect(
            loaded["names"].tolist() == names and int(loaded["depths"]) == len(names),
            f"{setting}: Nerfstudio finds every photo and its depth",
        )
        checks.expect(turned < TINY, f"{setting}: Nerfstudio does not turn the cameras")
        checks.expect(left < 1e-3, f"{setting}: the way back restores the cameras")
        if setting == "still":
            checks.expect(moved < TINY, "with our command no camera moves")
            checks.expect(
                np.abs(loaded["points"] - points).max() < TINY,
                "with our command the start points stay where they are",
            )
    started = time.monotonic()
    settings = train(FOLDER, Path("/tmp/trained"), STEPS)
    print(f"{STEPS} steps took {time.monotonic() - started:.0f} s")
    call("ns-eval", "--load-config", settings, "--output-path", "/tmp/scores.json")
    scores = json.loads(Path("/tmp/scores.json").read_text())["results"]
    checks.expect(
        scores["psnr"] > 20,
        f"the default training reaches {scores['psnr']:.1f} dB on photos "
        f"that it did not use, after {STEPS} steps",
    )
    checks.finish()


PARTS = {
    "record": (record, "T4", 2, 12, 2, 6),
    "colmap": (open_with_colmap, "CPU", 4, 8, 3, 10),
    "nerfstudio": (open_with_nerfstudio, "L4", 2, 12, 4, 10),
}


def main() -> None:
    for part in sys.argv[1:] or PARTS:
        function, gpu, cores, memory_gib, expected, most = PARTS[part]
        job = Job(
            name=f"prove-folder-{part}",
            work="splat to dataset",
            note=f"proves the data set folder of one scene, part {part}",
            gpu=gpu,
            cores=cores,
            memory_gib=memory_gib,
            expected_minutes=expected,
            max_minutes=most,
        )
        [answer] = run_job(job, function, [()])
        if answer:
            print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
