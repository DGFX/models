"""Proves that COLMAP and Nerfstudio open our folder and leave its cameras alone."""

import json
import sys
import time
from pathlib import Path

import modal
import numpy as np

from models.splat_to_dataset.nerfstudio import call, nerfstudio_image, train
from shared.camera_picker.image import with_camera_picker
from shared.cameras import pinhole_cameras, read_colmap
from shared.checks import Checks
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply

SCENE = "/scenes/uco3d/74-1379-27044"
COUNT = 100
SIZE = (1024, 768)
FIELD_OF_VIEW = 75
FEATURES = 2048
STEPS = 2000
TINY = 1e-4
FOLDERS = Path("/work/folders")
FLIP = np.diag([1, -1, -1, 1])

app = modal.App()
image = with_camera_picker(gpu_image).add_local_python_source("shared", "models")
colmap_image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("pycolmap==4.2.1", "numpy==2.5.5", "opencv-python-headless")
    .add_local_python_source("shared", "models")
)
scenes_volume = modal.Volume.from_name(
    "dgfx-models-training-scenes"
).with_mount_options(read_only=True)
own_volume = modal.Volume.from_name(
    "dgfx-models-splat-to-dataset", create_if_missing=True
)

with image.imports():
    import torch

    from models.splat_to_dataset.folder import write_folder
    from shared.camera_picker.picker import pick_cameras

with colmap_image.imports():
    import cv2
    import pycolmap


@app.function(image=image, volumes={"/scenes": scenes_volume, "/work": own_volume})
@paid
def record(scene: str) -> dict[str, float | str]:
    splat = read_ply(Path(scene) / "splat.ply")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    picked = pick_cameras(splat, COUNT, SIZE, FIELD_OF_VIEW)
    chosen = time.monotonic()
    folder = FOLDERS / Path(scene).name
    write_folder(folder, splat, picked)
    written = time.monotonic()
    np.savez(
        FOLDERS / f"{folder.name}.npz",
        poses=np.stack([camera.world_to_camera for camera in picked.cameras]),
        focal=picked.cameras[0].focal,
    )
    own_volume.commit()
    return {
        "splats": len(splat),
        "seconds to pick": round(chosen - started, 1),
        "seconds to write": round(written - chosen, 1),
        "memory in GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "report": (folder / "report.json").read_text(),
    }


def depths_at(
    folder: Path, model: "pycolmap.Reconstruction"
) -> tuple[np.ndarray, np.ndarray]:
    """The depth of every point that COLMAP found, and our depth at the same pixel."""
    unit = json.loads((folder / "report.json").read_text())["depth_unit"]
    theirs, ours = [], []
    for photo in model.images.values():
        depth = cv2.imread(str(folder / "depths" / photo.name), cv2.IMREAD_UNCHANGED)
        points = [point for point in photo.points2D if point.has_point3D()]
        for point in points:
            column, row = point.xy.astype(int)
            place = model.points3D[point.point3D_id].xyz
            theirs.append((photo.cam_from_world() * place)[2])
            ours.append(depth[row, column] * unit)
    return np.array(theirs), np.array(ours)


@app.function(image=colmap_image, volumes={"/work": own_volume})
@paid
def open_with_colmap(name: str) -> None:
    folder, checks = FOLDERS / name, Checks()
    truth = np.load(FOLDERS / f"{name}.npz")
    model = pycolmap.Reconstruction(folder / "sparse" / "0")
    print(model.summary())
    photos = sorted(model.images.values(), key=lambda photo: photo.name)
    poses = np.stack([photo.cam_from_world().matrix() for photo in photos])
    moved = np.abs(poses - truth["poses"][:, :3]).max()
    checks.expect(len(photos) == len(truth["poses"]), "COLMAP opens every photo")
    checks.expect(moved < TINY, f"the cameras differ by at most {moved:.1e}")
    error = model.compute_mean_reprojection_error()
    checks.expect(error < 0.01, f"our start points lie {error:.4f} pixels off")

    database, target = Path("/tmp/database.db"), Path("/tmp/found")
    target.mkdir()
    camera = next(iter(model.cameras.values()))
    pycolmap.extract_features(
        database,
        folder / "images",
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options={
            "camera_model": "PINHOLE",
            "camera_params": ",".join(map(str, camera.params)),
        },
        extraction_options={"sift": {"max_num_features": FEATURES}},
    )
    pycolmap.match_exhaustive(database)
    found = pycolmap.triangulate_points(
        model, database, folder / "images", target, refine_intrinsics=False
    )
    print(found.summary())
    error = found.compute_mean_reprojection_error()
    checks.expect(
        found.num_points3D() > 1000 and error < 1,
        f"COLMAP finds {found.num_points3D()} points of its own in our photos, "
        f"with our cameras they lie {error:.2f} pixels off",
    )
    theirs, ours = depths_at(folder, found)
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


@app.function(image=nerfstudio_image, volumes={"/work": own_volume})
@paid
def open_with_nerfstudio(name: str) -> None:
    folder, checks = FOLDERS / name, Checks()
    print(call("colmap", "model_analyzer", "--path", folder / "sparse" / "0"))
    script = Path(__file__).with_name("nerfstudio_cameras.py")
    print(call("python3.10", script, folder, "/tmp/loaded.npz"))
    loaded, truth = np.load("/tmp/loaded.npz"), np.load(FOLDERS / f"{name}.npz")
    ours = np.stack([np.linalg.inv(pose) @ FLIP for pose in truth["poses"]])
    points = pinhole_cameras(read_colmap(folder / "sparse" / "0"))
    checks.expect(len(points) == len(ours), "our own reader finds the same photos")
    for setting in ("still", "default"):
        poses = loaded[f"{setting}_poses"]
        scale = float(loaded[f"{setting}_scale"])
        moved = np.abs(poses[:, :3, 3] - ours[:, :3, 3]).max()
        turned = np.abs(poses[:, :3, :3] - ours[:, :3, :3]).max()
        restored = back(poses, loaded[f"{setting}_transform"], scale)
        left = np.abs(restored - ours).max()
        print(
            f"{setting}: scale {scale:.4f}, cameras moved by up to {moved:.4f}, "
            f"turned by up to {turned:.1e}, after the way back {left:.1e} is left"
        )
        checks.expect(turned < TINY, f"{setting}: Nerfstudio does not turn the cameras")
        checks.expect(left < 1e-3, f"{setting}: the way back restores the cameras")
        if setting == "still":
            checks.expect(moved < TINY, "with our command no camera moves")
        checks.expect(
            int(loaded[f"{setting}_depths"]) == len(ours),
            f"{setting}: Nerfstudio finds the depth of every photo",
        )
    started = time.monotonic()
    settings = train(folder, Path("/tmp/trained"), STEPS)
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
    "record": (record, "T4", 2, 12, 3, 8),
    "colmap": (open_with_colmap, "CPU", 4, 8, 3, 10),
    "nerfstudio": (open_with_nerfstudio, "T4", 2, 12, 4, 10),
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
        scene = SCENE if part == "record" else Path(SCENE).name
        [answer] = run_job(job, function, [(scene,)])
        if answer:
            print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
