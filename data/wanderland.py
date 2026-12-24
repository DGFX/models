import csv
import tarfile
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import (
    SCENES,
    WORK,
    CopiedScene,
    Expected,
    FailedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import (
    RemoteFile,
    list_hugging_face_files,
    read_file,
    save_file,
)
from data.scene import (
    SceneFacts,
    SceneWriter,
    decode_photo,
    spread,
    write_cameras,
)
from data.wanderland_right_camera import (
    Correction,
    find_shared_lens,
    find_shifts,
    measure_misfit,
    read_fisheyes,
)
from shared.cameras import (
    Camera,
    Reconstruction,
    pinhole_cameras,
    read_lenses_binary,
    read_photos_binary,
)
from shared.modal_jobs import Job, paid, run_job

REPOSITORY = "ai4ce/wanderland"
REVISION = "2ef8b26ff077af751bb37440b5d8fc6b27f8acbc"
MACHINE = Machine(cores=2, memory_gib=6, max_containers=10)
WANTED_POINTS = 4_000_000
# How much worse the right photos may fit than the left ones, in pixels of a photo that
# is 800 wide. In 11 measured scenes this was at most 3.4 for the middle and the border
# and 4 for a photo. A scene with wrong photos had 18 for a photo.
ALLOWED_SHIFTS = {"middle": 5, "border": 5, "photo": 10}

# A trial with `--first 5` meets every hard case.
FIRST_SCENES = (
    "1UOx184Z-XeVgbnuTlNx32yXsaJ1e1z4X",  # showcase
    "11RJ4JOdXaDyGqkcyILY-RlltY3pnbPwO",  # indoors
    "1X-FTet-MHC1ORsj3PgB3hIT5WNYNHasx",  # nvs_split_assignment_error
    "1r5lUqnh3oG7GxQ0BoBlQ6a8er5UgOxZb",  # floaters
    "1HHOlA_OVT8uLx8n8ifkrCKN5fA4Yx2E9",  # the most to download
)

# Our camera check found 10 to 49 px between the photos of the first eight. The photos
# of the last two share too little, so nothing proves their cameras.
WITHOUT_RIGHT_CAMERAS = (
    "1160-uaebkLWzoBR7OBT-N-GgzY25LvBl",
    "12rj2QV_eWP55pO5EO5Q4NIEuh9rdj2CU",
    "14ERV3epFP1HQn4_N5ihWVs619-UWtcvM",
    "1LNsWEfN7zxCk-nucJAUYt-LGSpFDehea",
    "1MZa7ZCvvr1VknD7qhsf4xmOHxB59JC0Y",
    "1Mjyj3Fk5083i0j54y1nLOW4VAMGN2DyN",
    "1TSRYJudJ4LfafiMabRZluhZLmOy2rOpf",
    "1bcXHl3zreQHakoBCSzcl-1vzo0SmEG1t",
    "10lc59fSv-yyzGQHu4WOd8phl5Kv4JSb_",
    "14EautMCmTTZwmCG16gn0bvinRVXrb94C",
)

# Each pair is one recording that is in the release under two names.
SAME_RECORDING = (
    ("1m1m4wMs5z06JW7Yqo6_TwR5kpTvXmti9", "1YY3lCpTdoiMv1pobFOCNCActX_CmLUNK"),
    ("1dDAsriIkKz8igyrvIjqsNplZfisRdPtW", "19RQfQIo24JnMWX6BregtBuE_XcZAMP1Y"),
    ("1QRzXVJXc6bh93k-RFAF_3Xejcuwq0lDu", "1gp79EqqtUL1T-r6RzYFSpT9PsVIvVPi9"),
    ("1VN5dtz1jWm7aTpJNaTkmC9ycT8MpPWqU", "1JMTkjBANX0q8xHds4JOg9zTMOw7p_oLb"),
    ("16w22iJ0xpqqUZNRkju9HZ5jfrk7ztxta", "13GEKdOVVUeTNlkO4VQ1VMa7D918MT8Ee"),
    ("1ycE7ozV1KXbaE8MrB6NHzOiahZpfe_uu", "1xi5qWLdGI9MNn8JKCxtMFZ4VH92_f0kw"),
    ("1PSTUQdBUips9hYmo-5SSgTnG1eGkPym6", "1HUMPdVWR_q2BB3_EXmiurgVAEwBFb55k"),
    ("1KBhADrmMLB4lGjOq5zQMJ2Y229q8lZuT", "1KkAYvH9RSZixv2-XP0_YmG1lJhV7ShU3"),
    ("1fP2d_Jk3pnvBKHMZHD7GL4FGl4T3stvn", "11Agoaz0TrX32bq-fgfCTaedtIabItGnc"),
)

app = modal.App(image=image, volumes={str(SCENES): volume})


@cache
def read_manifest() -> dict[str, dict[str, str]]:
    """Returns the rows of the wanted scenes, after the first ones the best tier."""
    content = read_file(
        RemoteFile(
            f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
            "wanderland_public_manifest.csv",
            49267,
            "git:a349b9c16dab327bf4210721e30125f4f98d81c5",
        )
    )
    tiers = ("showcase", "evaluation_ready", "training_ready")
    rows = [
        row
        for row in csv.DictReader(content.decode().splitlines())
        if row["release_version"] == "v1"
        and not {"pose_scale", "bad_mask"} & set(row["quality_tags"].split("|"))
        and row["scene_id"] not in WITHOUT_RIGHT_CAMERAS
    ]
    rows.sort(
        key=lambda row: (
            row["scene_id"] not in FIRST_SCENES,
            tiers.index(row["quality_tier"]),
        )
    )
    return {row["scene_id"]: row for row in rows}


def read_members(archive: Path, names: Collection[str]) -> dict[str, bytes]:
    contents = {}
    with tarfile.open(archive) as members:
        for member in members:
            name = Path(member.name).name
            if name in names and (content := members.extractfile(member)):
                contents[name] = content.read()
    return contents


def get_voxels(positions: NDArray[np.float32], voxel: float) -> NDArray[np.int64]:
    voxels = np.zeros(len(positions), np.int64)
    # One axis at a time, because the biggest scene has 81 million points.
    for places in positions.T:
        cells = ((places - places.min()) / voxel).astype(np.int64)
        voxels = voxels * (cells.max() + 1) + cells
    return voxels


def thin(positions: NDArray[np.float32]) -> NDArray[np.int64]:
    """Returns the numbers of about 4 million points, one in each filled voxel."""
    voxel = 0.05
    for _ in range(6):
        voxels = get_voxels(positions, voxel)
        # Counting one voxel in 64 is enough to find the size. The factor spreads
        # neighbours over the whole range of 64 bits.
        scattered = voxels.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        filled = 64 * len(np.unique(voxels[scattered >> np.uint64(58) == 0]))
        if abs(filled / WANTED_POINTS - 1) < 0.03:
            break
        # Laser points lie on surfaces, so their number falls with the square.
        voxel *= (filled / WANTED_POINTS) ** 0.5
    return np.unique(get_voxels(positions, voxel), return_index=True)[1]


def read_points(laser: Path) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Returns the positions and the colours of about 4 million points."""
    with laser.open("rb") as ply:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += ply.readline()
        points = np.memmap(
            ply,
            [(axis, "<f8") for axis in "xyz"]
            + [(colour, "u1") for colour in ("red", "green", "blue")],
            mode="r",
            offset=len(header),
        )
    if f"element vertex {len(points)}\n".encode() not in header:
        raise ValueError(f"{laser.name}: {len(points)} points, but {header.decode()}")
    positions = np.stack([points[axis].astype(np.float32) for axis in "xyz"], axis=1)
    if len(points) > WANTED_POINTS:
        kept = thin(positions)
        positions, points = positions[kept], points[kept]
    colours = [points[colour] for colour in ("red", "green", "blue")]
    return positions, np.stack(colours, axis=1)


def read_cameras(lenses: bytes, photos: bytes) -> dict[str, Camera]:
    without_points = np.empty(0), np.empty(0)
    return pinhole_cameras(
        Reconstruction(
            read_lenses_binary(lenses), read_photos_binary(photos), *without_points
        )
    )


def get_roles(
    train: Collection[str], val: Collection[str], *, are_known: bool
) -> dict[str, Literal["train", "val", "unknown"]]:
    if not are_known:
        return dict.fromkeys(spread({*train, *val}, 200), "unknown")
    return {
        **dict.fromkeys(spread(train, 100), "train"),
        **dict.fromkeys(spread(val, 100), "val"),
    }


def only_left(names: Collection[str]) -> list[str]:
    return [name for name in names if name.startswith("left_")]


def do_right_photos_fit(
    scene: str,
    photos: Mapping[str, NDArray[np.uint8]],
    cameras: Mapping[str, Camera],
    points: tuple[NDArray[np.float32], NDArray[np.uint8]],
) -> bool:
    """Compares photos of each side with the laser points."""
    positions, colours = points
    shades = colours @ np.array([0.299, 0.587, 0.114], np.float32)

    def measure(names: Collection[str], count: int) -> dict[str, float | None]:
        shifts = [
            find_shifts(photos[name], cameras[name], positions, shades)
            for name in spread(names, count)
        ]
        return measure_misfit(shifts)

    # Most scenes need 12 photos. Some show little that can be found again.
    for count in (12, 48):
        left = measure(only_left(photos), count)
        right = measure(set(photos) - set(only_left(photos)), count)
        print(f"{scene}: shift of the left photos {left}, of the right photos {right}")
        if None not in (*left.values(), *right.values()):
            break
    return all(
        shift is not None and shift <= (left[part] or 0) + ALLOWED_SHIFTS[part]
        for part, shift in right.items()
    )


def write_recording(scene: str, writer: SceneWriter) -> SceneFacts:
    row = read_manifest()[scene]
    path = row["data_path"]
    tags = [tag for tag in row["quality_tags"].split("|") if tag]
    files = list_hugging_face_files(REPOSITORY, REVISION, path)

    def read_names(split: str) -> list[str]:
        return read_file(files[f"{path}/nvs_split/{split}.txt"]).decode().split()

    train, val = read_names("train"), read_names("val")
    are_known = not ("nvs_split_assignment_error" in tags or set(train) & set(val))
    roles = get_roles(train, val, are_known=are_known)
    roles_of_left = get_roles(only_left(train), only_left(val), are_known=are_known)
    fisheyes = read_fisheyes(read_file(files[f"{path}/transforms.json"]))
    cameras = read_cameras(
        read_file(files[f"{path}/sparse/0/cameras.bin"]),
        read_file(files[f"{path}/sparse/0/images.bin"]),
    )
    with TemporaryDirectory() as temporary:
        downloads = Path(temporary)
        targets = {
            name: downloads / name
            for name in ("raw_pcd.ply", "images.tar.gz", "images_mask.tar.gz")
        }
        # One scene has no splat.
        if f"{path}/3dgs.ply" in files:
            targets["3dgs.ply"] = writer.folder / "splat.ply"
        with ThreadPoolExecutor() as threads:
            saves = [
                threads.submit(save_file, files[f"{path}/{name}"], target)
                for name, target in targets.items()
            ]
            for save in saves:
                save.result()

        names = {*roles, *roles_of_left}
        contents = read_members(downloads / "images.tar.gz", names)
        photos = {name: decode_photo(name, contents[name]) for name in names}
        contents = read_members(downloads / "images_mask.tar.gz", names)
        masks = {
            name: decode_photo(name, contents[name])[..., 0] > 127 for name in names
        }
        points = read_points(downloads / "raw_pcd.ply")

    correction = Correction.between(
        find_shared_lens(cameras.values()), fisheyes["left"], fisheyes["right"]
    )
    for name in set(cameras) - set(only_left(cameras)):
        cameras[name] = correction.correct_camera(cameras[name])
        if name in photos:
            photos[name] = correction.correct_photo(photos[name])
            masks[name] = correction.correct_mask(masks[name])
    # The lists of three scenes name only photos of the left camera.
    is_right_listed = roles != roles_of_left
    has_right = is_right_listed and do_right_photos_fit(
        scene, {name: photos[name] for name in roles}, cameras, points
    )
    if not has_right:
        roles = roles_of_left
        cameras = {name: cameras[name] for name in only_left(cameras)}

    def write_photo(name: str) -> None:
        writer.write_photo(
            name.replace(".png", ".jpg"),
            photos[name],
            camera=cameras[name],
            mask=masks[name],
        )

    with ThreadPoolExecutor(4) as threads:
        list(threads.map(write_photo, roles))
    writer.write_points(*points)
    write_cameras(
        writer.folder / "sparse/all",
        [
            replace(camera, name=name.replace(".png", ".jpg"))
            for name, camera in cameras.items()
        ],
    )

    notes = [
        (
            "The authors also trained the splat with extra views that a network made, "
            "so the photos are the truth and the splat is not."
        ),
        "The splat was trained at a field of view of 120 degrees, the photos have 90.",
        (
            "The masks hide only the black ellipses that the source painted over heads "
            "and number plates, not the rest of a person or a car."
        ),
    ]
    if has_right:
        notes.append(
            "The photos of the right camera were corrected. The source flattened them "
            "with the lens of the left camera, so they were turned against their "
            "cameras. We drew them again with their own lens from transforms.json. "
            "Their view is a little narrower, so that every pixel has a source."
        )
    elif not is_right_listed:
        notes.append(
            "Only the photos of the left camera are here, because the training and "
            "validation lists of the source name no other ones."
        )
    else:
        notes.append(
            "Only the photos of the left camera are here. The source flattened the "
            "right ones with the lens of the left camera, and after our correction "
            "they still did not fit the laser points as well as the left ones, or "
            "too little was found in them to tell."
        )
    if not are_known:
        notes.append(
            "Nobody can say which photos the splat has seen, because the source mixed "
            "up its lists of training and validation photos."
        )
    for pair in SAME_RECORDING:
        if scene in pair:
            other = pair[1 - pair.index(scene)]
            notes.append(f"The scene {other} is the same recording with another splat.")
    return SceneFacts(
        url=f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}/{path}",
        revision=REVISION,
        licence="Apache-2.0",
        credit="Wanderland, Liu et al., arXiv 2511.20620",
        units="metres",
        # The photos of every scene with a level camera say so: y points down here.
        up=(0, -1, 0),
        defects=tags,
        notes=notes,
        mask_white="keep",
        roles={name.replace(".png", ".jpg"): role for name, role in roles.items()},
    )


@app.function()
@paid
def list_recordings() -> dict[str, Expected]:
    files = list_hugging_face_files(REPOSITORY, REVISION, "data/v1")

    def get_size(row: Mapping[str, str], name: str) -> int:
        file = files.get(f"{row['data_path']}/{name}")
        return file.size or 0 if file else 0

    expected = {}
    for scene, row in read_manifest().items():
        splat = get_size(row, "3dgs.ply")
        rest = get_size(row, "raw_pcd.ply") + get_size(row, "images.tar.gz")
        # Measured on five scenes: 200 photos and 4 million points are 0.1 GB.
        expected[scene] = Expected(
            seconds=20 + (splat + rest) / 64e6, bytes=splat + 0.1e9
        )
    return expected


@app.function()
@paid
def copy_recording(scene: str) -> CopiedScene | FailedScene | None:
    return copy_scene("wanderland", scene, write_recording)


def main(first: int | None) -> None:
    listing = Job(
        name="list-wanderland",
        work=WORK,
        note="list the scenes of Wanderland",
        expected_minutes=0.3,
        max_minutes=5,
        cores=1,
        memory_gib=1,
    )
    (scenes,) = run_job(listing, list_recordings, [()])
    copy_scenes("wanderland", copy_recording, scenes, MACHINE, first)
