import json
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from typing import Literal

import modal
import numpy as np
import OpenEXR  # ty: ignore[import-not-found]
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from data.copying import (
    SCENES,
    CopiedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteFile, list_hugging_face_files, read_file, save_file
from data.scene import (
    Camera,
    Lens,
    SceneFacts,
    SceneWriter,
    decode_photo,
    spread,
    write_cameras,
)

REPOSITORY = "akimanje/SplatPipe-3DGS-DataSets"
REVISION = "620fc239eeed9f51545480f029124dbf7afc95c0"
MACHINE = Machine(cpu=1, memory_gib=2, max_containers=8)

# The captures with camera poses, without a recording of a screen and one with broken
# colours. The first five are different in what they have: depth, a video, an object,
# no splat, and an empty splat file with thousands of photos.
KINDS: dict[str, Literal["room", "object"]] = {
    "room-20261212-125815": "room",
    "pocker-20261216-143353": "room",
    "horseshoe-20261213-160446": "object",
    "lounge-20261216-142416": "room",
    "building-20261215-103026": "room",
    "amazon-like-20261216-135722": "room",
    "building-20261210-094506": "room",
    "building-20261213-161225": "room",
    "building-20261215-074607": "room",
    "building-20261215-100912": "room",
    "construction-20261216-073538": "room",
    "decagon-20261215-090833": "room",
    "desky-20261213-163524": "room",
    "hallway-one-20261216-150918": "room",
    "office-20261214-133159": "room",
    "plant-20261216-144844": "object",
    "room-20261210-095013": "room",
    "room-20261212-164253": "room",
    "room-20261212-214913": "room",
    "room-20261213-004254": "room",
    "room-20261214-141959": "room",
    "room-20261214-152836": "room",
    "room-20261216-132502": "room",
    "stoney-20261212-104131": "object",
    "videoimport-20261213-233908": "room",
}

app = modal.App(
    "dgfx-models-copy-splatpipe", image=image, volumes={str(SCENES): volume}
)


@dataclass(frozen=True)
class Capture:
    """`files` are by their path in the capture, `photos` are the ones we take."""

    files: Mapping[str, RemoteFile]
    cameras: Mapping[str, Camera]
    photos: list[str]

    @property
    def splat(self) -> RemoteFile | None:
        """One capture has a splat file of 435 bytes without a single splat."""
        file = self.files.get("splat_trained.ply")
        return file if file and (file.size or 0) > 1000 else None


def read_rows(file: RemoteFile) -> Iterator[list[str]]:
    for line in read_file(file).decode().splitlines():
        if not line.startswith("#"):
            yield line.split()


def parse_cameras(files: Mapping[str, RemoteFile]) -> dict[str, Camera]:
    lenses = {}
    for lens_id, model, width, height, *numbers in read_rows(
        files["sparse/0/cameras.txt"]
    ):
        if model != "PINHOLE":
            raise ValueError(f"camera model {model} is not a pinhole")
        lenses[lens_id] = Lens(int(width), int(height), *map(float, numbers))

    cameras = {}
    # The line after each photo holds its 2D points, and here it is empty.
    for _, *pose, lens_id, name in list(read_rows(files["sparse/0/images.txt"]))[::2]:
        numbers = np.array(pose, float)
        rotation = Rotation.from_quat(numbers[:4], scalar_first=True).as_matrix()
        world_to_camera = np.column_stack([rotation, numbers[4:]])
        cameras[name] = Camera(lenses[lens_id], world_to_camera)
    return cameras


def open_capture(name: str) -> Capture:
    folder = f"captures/{name}"
    files = {
        path.removeprefix(f"{folder}/"): file
        for path, file in list_hugging_face_files(REPOSITORY, REVISION, folder).items()
    }
    cameras = parse_cameras(files)
    return Capture(files, cameras, spread(cameras, 400))


def get_mask_path(photo: str) -> str:
    return f"masks/{photo}.png"


def get_depth_path(photo: str) -> str:
    return f"depth/{photo.removesuffix('.jpg')}.depth.exr"


def read_depth(file: RemoteFile) -> NDArray[np.float32]:
    with OpenEXR.File(BytesIO(read_file(file))) as exr:
        return exr.channels()["Y"].pixels


def describe(name: str, capture: Capture) -> SceneFacts:
    files = capture.files
    session = json.loads(read_file(files["capture.json"]))
    is_metric = session["metric_scale"]
    defects = []
    if is_metric:
        defects.append(
            "The camera poses are the first guesses of the phone, not refined with "
            "the photos."
        )
    if "capture_report.json" in files:
        report = json.loads(read_file(files["capture_report.json"]))
        defects += [
            f"{item['name']}: {item['value']}, wanted is {item['target']}"
            for item in report.get("readiness", report)["items"]
            # Names with a dot in front are parts of the item above them.
            if item["status"] == "fail"
            and not item["name"].startswith("\N{MIDDLE DOT}")
        ]

    notes = []
    if capture.splat and "object_bounds.json" in files:
        notes.append(
            "The splat is cropped to a box. The source also has the whole one, "
            "splat_trained_full.ply."
        )
    masks = sum(get_mask_path(photo) in files for photo in capture.photos)
    if 0 < masks < len(capture.photos):
        notes.append(f"The source has masks for only {masks} of these photos.")
    if any(get_depth_path(photo) in files for photo in capture.photos):
        notes.append(
            "The depth is from the LiDAR of the phone, with every value. The source "
            "also has maps that say how sure the phone was, and we did not copy them."
        )
    return SceneFacts(
        url=f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}/captures/{name}",
        revision=REVISION,
        licence="CC BY 4.0",
        credit="Sablesync / Splatpipe",
        kind=KINDS[name],
        units="metres" if is_metric else "unknown",
        up=(0, 1, 0) if is_metric else None,
        defects=defects,
        notes=notes,
        mask_white="keep" if masks else None,
        roles=dict.fromkeys(capture.photos, "unknown") if capture.splat else {},
        scores={"quality_score": session["quality_score"]}
        if session["quality_score"] is not None
        else {},
    )


def write_capture(name: str, writer: SceneWriter) -> SceneFacts:
    capture = open_capture(name)
    files = capture.files

    def write_photo(photo: str) -> None:
        mask = files.get(get_mask_path(photo))
        depth = files.get(get_depth_path(photo))
        writer.write_photo(
            photo,
            read_file(files[f"images/{photo}"]),
            camera=capture.cameras[photo],
            mask=decode_photo(photo, read_file(mask))[..., 0] > 127 if mask else None,
            depth=read_depth(depth) if depth else None,
        )

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, capture.photos))
    save_file(files["points3D.ply"], writer.folder / "points.ply")
    if capture.splat:
        save_file(capture.splat, writer.folder / "splat.ply")
    if len(capture.cameras) > len(capture.photos):
        write_cameras(writer.folder / "sparse/all", capture.cameras)
    return describe(name, capture)


def count_photo_files(name: str) -> int:
    capture = open_capture(name)
    return sum(
        path in capture.files
        for photo in capture.photos
        for path in (f"images/{photo}", get_mask_path(photo), get_depth_path(photo))
    )


@app.function(cpu=1, memory=1024, timeout=300, max_containers=1, scaledown_window=2)
def list_captures() -> dict[str, float]:
    """Returns the captures and the files to download for each.

    Small files take almost as long as large ones, so their number says more about
    the time than their bytes.
    """
    with ThreadPoolExecutor(8) as threads:
        return dict(zip(KINDS, threads.map(count_photo_files, KINDS), strict=True))


@app.function(
    cpu=MACHINE.cpu,
    memory=int(MACHINE.memory_gib * 1024),
    max_containers=MACHINE.max_containers,
    timeout=1200,
    scaledown_window=2,
)
def copy_capture(name: str) -> CopiedScene | None:
    return copy_scene("splatpipe", name, write_capture, MACHINE)


@app.local_entrypoint()
def main(first: int | None = None) -> None:
    copy_scenes(copy_capture, list_captures.remote(), MACHINE, first)
