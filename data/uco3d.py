import hashlib
import json
import shutil
import sqlite3
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from functools import cache, lru_cache
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import Literal

import av
import cv2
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
from data.download import RemoteFile, RemoteZip, list_hugging_face_files, save_file
from data.scene import SceneFacts, SceneWriter, encode, spread, write_cameras
from shared.cameras import Camera
from shared.modal_jobs import Job, paid, run_job
from shared.splats import Splat, build_splat

REPOSITORY = "facebook/uco3d"
REVISION = "56f6662a6aada86f8da7a6087330ba46e7e48dd3"
LOCKED_KINDS = (
    "guitar",
    "hair_dryer",
    "seashell",
    "stapler_stapling_machine",
    "umbrella",
)
OBJECTS = SCENES / "uco3d/objects.sqlite"
LEFT_OUT_PIXELS = 190
LARGEST_PATCH_DISTANCE = 6
# The object 27784-12871-40918 has 4.1 million splats instead of 250,000. It needs
# 6 GiB, and more memory for every object would break the limit for one run.
MACHINE = Machine(cores=1, memory_gib=1.5, max_containers=8)

Box = tuple[int, int, int, int]

app = modal.App(image=image, volumes={str(SCENES): volume})


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    is_bad: bool


@dataclass(frozen=True)
class ChosenObject:
    name: str
    split: Literal["train", "val", "locked"]
    is_bad: bool
    has_photos: bool


def shuffle(names: Iterable[str]) -> list[str]:
    """The order looks random, but it is the same in every run."""
    return sorted(names, key=lambda name: hashlib.sha256(name.encode()).digest())


def choose(candidates: Sequence[Candidate]) -> list[ChosenObject]:
    names = defaultdict[tuple[str, bool], list[str]](list)
    for candidate in candidates:
        names[candidate.kind, candidate.is_bad].append(candidate.name)
    taken_uploads = set[str]()
    chosen: list[ChosenObject] = []

    def take(kind: str, count: int, *, is_bad: bool) -> list[str]:
        """Two objects with the same second number may come from the same person."""
        taken = []
        for name in shuffle(names[kind, is_bad]):
            upload = name.split("-")[1]
            if len(taken) < count and upload not in taken_uploads:
                taken_uploads.add(upload)
                taken.append(name)
        names[kind, is_bad] = [
            name for name in names[kind, is_bad] if name not in taken
        ]
        return taken

    for kind in LOCKED_KINDS:
        for is_bad, count in ((True, 3), (False, 17)):
            taken = take(kind, count, is_bad=is_bad)
            if len(taken) < count:
                raise ValueError(f"{kind} has only {len(taken)} of {count} objects")
            chosen += [ChosenObject(name, "locked", is_bad, True) for name in taken]

    # Kinds with few objects choose first, so that as many kinds as possible get one.
    kinds = sorted(
        shuffle({kind for kind, _ in names} - set(LOCKED_KINDS)),
        key=lambda kind: len(names[kind, False]),
    )
    good = {kind: taken for kind in kinds if (taken := take(kind, 1, is_bad=False))}
    bad: dict[str, list[str]] = {}
    for kind in shuffle(good):
        if len(bad) < 185 and (taken := take(kind, 1, is_bad=True)):
            bad[kind] = taken
    val_kinds = [
        *list(bad)[:20],
        *[kind for kind in shuffle(good) if kind not in bad][:90],
    ]
    train_kinds = [kind for kind in shuffle(good) if kind not in val_kinds]
    missing = 1300 - len(chosen) - len(good) - len(bad)
    for kind in train_kinds:
        if missing > 0 and (taken := take(kind, 1, is_bad=False)):
            good[kind] = good[kind] + taken
            missing -= 1

    chosen += [
        ChosenObject(name, "val", is_bad, True)
        for is_bad, objects in ((True, bad), (False, good))
        for kind in val_kinds
        for name in objects.get(kind, [])
    ]
    photos_left = {True: 100 - 15 - 20, False: 500 - 85 - 110}
    for is_bad, objects in ((True, bad), (False, good)):
        train = shuffle(name for kind in train_kinds for name in objects.get(kind, []))
        chosen += [
            ChosenObject(name, "train", is_bad, place < photos_left[is_bad])
            for place, name in enumerate(train)
        ]
    return chosen


def mix(chosen: Iterable[ChosenObject]) -> list[ChosenObject]:
    """Starts with one bad object, one good one of every split and one without photos."""
    by_name = {scene.name: scene for scene in chosen}
    places = Counter[str]()
    ranks = {}
    for name in shuffle(by_name):
        scene = by_name[name]
        group = "bad" if scene.is_bad else scene.split
        if not scene.has_photos:
            group = "without photos"
        ranks[name] = places[group], group
        places[group] += 1
    return [by_name[name] for name in sorted(ranks, key=lambda name: ranks[name])]


@cache
def list_files() -> dict[str, RemoteFile]:
    return list_hugging_face_files(REPOSITORY, REVISION)


@lru_cache(maxsize=3)
def open_part(content: str, part: int) -> RemoteZip:
    return RemoteZip(list_files()[f"part_{content}_{part:04d}.zip"])


def find_splat_parts(names: set[str]) -> dict[str, int]:
    def list_objects(path: str) -> dict[str, int]:
        members = RemoteZip(list_files()[path]).members
        part = int(path.removesuffix(".zip")[-4:])
        return {
            member.split("/")[2]: part
            for member in members
            if member.endswith("/gaussian_splats/meta.json")
        }

    paths = [path for path in list_files() if path.startswith("part_gaussian_splats_")]
    with ThreadPoolExecutor(16) as threads:
        parts = {
            name: part
            for objects in threads.map(list_objects, paths)
            for name, part in objects.items()
            if name in names
        }
    if missing := names - parts.keys():
        raise ValueError(f"no archive has the splats of {sorted(missing)}")
    return parts


def save_objects(annotations: Path) -> None:
    """Writes the chosen objects, with all that the source says about them."""
    draft = Path("/tmp/objects.sqlite")
    draft.unlink(missing_ok=True)
    with sqlite3.connect(draft) as objects:
        objects.execute("ATTACH ? AS source", (str(annotations),))
        candidates = objects.execute(
            """
            SELECT sequence_name, category,
                   _reconstruction_quality_gaussian_splats < -0.12
            FROM source.sequence_annots
            WHERE _gaussian_splats_n_gaussians > 0 AND (
                _reconstruction_quality_gaussian_splats > 1
                AND _reconstruction_quality_viewpoint > 1
                AND _reconstruction_quality_gaussian_splats_psnr > 30
                OR _reconstruction_quality_gaussian_splats < -0.12
                AND _reconstruction_quality_viewpoint > 0.9
            )
            """
        )
        chosen = choose([Candidate(*row[:2], bool(row[2])) for row in candidates])
        parts = find_splat_parts({scene.name for scene in chosen})
        objects.execute(
            "CREATE TABLE choice (sequence_name PRIMARY KEY, split, is_bad, has_photos, "
            "splat_part)"
        )
        objects.executemany(
            "INSERT INTO choice VALUES (?, ?, ?, ?, ?)",
            [(*astuple(scene), parts[scene.name]) for scene in chosen],
        )
        objects.execute(
            """
            CREATE TABLE objects AS SELECT *
            FROM choice JOIN source.sequence_annots USING (sequence_name)
            ORDER BY choice.rowid
            """
        )
        objects.execute(
            """
            CREATE TABLE frames AS
            SELECT sequence_name, frame_number, frame_timestamp, _image_size,
                   _viewpoint_R, _viewpoint_T, _viewpoint_focal_length,
                   _viewpoint_principal_point, _viewpoint_colmap_distortion_coeffs
            FROM choice JOIN source.frame_annots USING (sequence_name)
            ORDER BY choice.rowid, frame_number
            """
        )
        objects.execute("CREATE INDEX frames_of_object ON frames (sequence_name)")
        objects.execute("DROP TABLE choice")
    OBJECTS.parent.mkdir(exist_ok=True)
    unfinished = OBJECTS.with_suffix(".unfinished")
    shutil.copyfile(draft, unfinished)
    unfinished.rename(OBJECTS)
    volume.commit()


def select(query: str, *values: str) -> list[sqlite3.Row]:
    objects = sqlite3.connect(f"file:{OBJECTS}?immutable=1", uri=True)
    objects.row_factory = sqlite3.Row
    return objects.execute(query, values).fetchall()


@app.function()
@paid
def list_objects() -> list[ChosenObject]:
    """Chooses the objects in the first run and reads them from the volume later."""
    if not OBJECTS.exists():
        archive = Path("/tmp/metadata.zip")
        save_file(list_files()["metadata.zip"], archive)
        with zipfile.ZipFile(archive) as metadata:
            annotations = metadata.extract("metadata.sqlite", "/tmp")
        save_objects(Path(annotations))
    rows = select("SELECT sequence_name, split, is_bad, has_photos FROM objects")
    return mix(ChosenObject(*row[:2], bool(row[2]), bool(row[3])) for row in rows)


def read_arrays(content: bytes) -> Mapping[str, NDArray]:
    return np.load(BytesIO(content), allow_pickle=False)


def read_splat(read: Callable[[str], bytes]) -> Splat:
    """Unpacks a splat that gsplat 1.3.0 has stored as pictures."""
    meta = json.loads(read("meta.json"))
    count = meta["means"]["shape"][0]

    def scale(name: str, levels: NDArray, highest: int) -> NDArray[np.float32]:
        lowest_value = np.array(meta[name]["mins"])
        highest_value = np.array(meta[name]["maxs"])
        values = levels / highest * (highest_value - lowest_value) + lowest_value
        return values.astype(np.float32)

    def read_picture(name: str) -> NDArray:
        pixels = cv2.imdecode(
            np.frombuffer(read(f"{name}.png"), np.uint8), cv2.IMREAD_UNCHANGED
        )
        if pixels is None or pixels.dtype != np.uint8:
            raise ValueError(f"{name}.png is not a picture with 8 bits")
        channels = pixels.reshape(count, -1)
        if channels.shape[1] == 1:
            return channels
        # OpenCV returns blue, green, red and then the fourth channel.
        return channels[:, [2, 1, 0, 3][: channels.shape[1]]]

    means = read_picture("means_u").astype(np.uint16) << 8 | read_picture("means_l")
    logarithms = scale("means", means, 65535)
    higher_terms = read_arrays(read("shN.npz"))
    clusters = scale(
        "shN", higher_terms["centroids"], 2 ** meta["shN"]["quantization"] - 1
    )
    view_colour = clusters[higher_terms["labels"]].reshape(count, -1, 3)
    base_colour = scale("sh0", read_picture("sh0"), 255)
    return build_splat(
        positions=np.sign(logarithms) * np.expm1(np.abs(logarithms)),
        log_sizes=scale("scales", read_picture("scales"), 255),
        rotations=scale("quats", read_picture("quats"), 255),
        opacity_logits=scale("opacities", read_picture("opacities"), 255),
        harmonics=np.concatenate([base_colour[:, None], view_colour], axis=1),
    )


@dataclass(frozen=True, eq=False)
class StraightLens:
    """The lens without distortion, and the maps that make a frame fit it."""

    width: int
    height: int
    focal: tuple[float, float]
    centre: tuple[float, float]
    x_map: NDArray
    y_map: NDArray

    def straighten(self, pixels: NDArray) -> NDArray:
        return cv2.remap(pixels, self.x_map, self.y_map, cv2.INTER_LINEAR)


@lru_cache(maxsize=4)
def parse_lens(
    size: bytes, focal_length: bytes, principal_point: bytes, distortion: bytes
) -> StraightLens:
    height, width = map(int, np.frombuffer(size, "<i4"))
    half = min(width, height) / 2
    fx, fy = np.frombuffer(focal_length, "<f4").astype(float) * half
    x_offset, y_offset = np.frombuffer(principal_point, "<f4").astype(float) * half
    # OpenCV counts from the centre of the first pixel, COLMAP from its corner.
    matrix = np.array(
        [
            [fx, 0, width / 2 - x_offset - 0.5],
            [0, fy, height / 2 - y_offset - 0.5],
            [0, 0, 1],
        ]
    )
    coefficients = np.frombuffer(distortion, "<f4").astype(float)
    straight, _ = cv2.getOptimalNewCameraMatrix(
        matrix, coefficients, (width, height), 0, (width, height)
    )
    x_map, y_map = cv2.initUndistortRectifyMap(
        matrix, coefficients, None, straight, (width, height), cv2.CV_16SC2
    )
    return StraightLens(
        width,
        height,
        focal=(float(straight[0, 0]), float(straight[1, 1])),
        centre=(float(straight[0, 2]) + 0.5, float(straight[1, 2]) + 0.5),
        x_map=x_map,
        y_map=y_map,
    )


def get_straight_lens(frame: sqlite3.Row) -> StraightLens:
    return parse_lens(
        frame["_image_size"],
        frame["_viewpoint_focal_length"],
        frame["_viewpoint_principal_point"],
        frame["_viewpoint_colmap_distortion_coeffs"],
    )


def get_photo_name(frame: sqlite3.Row) -> str:
    return f"{frame['frame_number']:06d}.jpg"


def parse_camera(frame: sqlite3.Row) -> Camera:
    """PyTorch3D multiplies from the right and has x left and y up."""
    rotation = np.frombuffer(frame["_viewpoint_R"], "<f4").reshape(3, 3)
    translation = np.frombuffer(frame["_viewpoint_T"], "<f4")
    world_to_camera = np.eye(4)
    world_to_camera[:3] = np.column_stack([rotation.T, translation])
    world_to_camera[:2] *= -1
    lens = get_straight_lens(frame)
    return Camera(
        name=get_photo_name(frame),
        width=lens.width,
        height=lens.height,
        focal=lens.focal,
        centre=lens.centre,
        world_to_camera=world_to_camera,
    )


def agree_with(up: NDArray, cameras: Sequence[Camera]) -> bool:
    """People hold a camera level and upright, and look down at an object.

    The source guesses the up direction, and some of its guesses are upside down.
    """
    axes = np.stack([camera.world_to_camera[:3, :3] for camera in cameras])
    sideways, downwards, forwards = (axes @ up).T
    is_level = np.sqrt(np.mean(sideways**2)) < 0.2
    return bool(is_level and downwards.mean() < 0 and forwards.mean() < 0)


def read_frames(
    video: bytes, timestamps: Sequence[float], pixel_format: str
) -> Iterator[NDArray]:
    with av.open(BytesIO(video), "r") as container:
        rate = container.streams.video[0].average_rate
        if rate is None:
            raise ValueError("the video has no frame rate")
        wanted = {round(timestamp * rate): timestamp for timestamp in timestamps}
        packets = [packet for packet in container.demux(video=0) if packet.size]
        if max(wanted) >= len(packets):
            raise ValueError(f"the video has only {len(packets)} frames")
        key_frames = [
            number for number, packet in enumerate(packets) if packet.is_keyframe
        ]
        for start, end in pairwise([*key_frames, len(packets)]):
            # Nothing after the last wanted frame matters until the next key frame.
            last = max(
                (number for number in wanted if start <= number < end), default=0
            )
            for number in range(start, last + 1):
                (frame,) = packets[number].decode()
                if number not in wanted:
                    continue
                if frame.time is None or abs(frame.time - wanted[number]) > 0.5 / rate:
                    raise ValueError(f"frame {number} is at {frame.time} s")
                if frame.rotation:
                    raise ValueError(f"the video is turned by {frame.rotation} degrees")
                yield frame.to_ndarray(format=pixel_format)


def find_flat_ellipse(is_flat: NDArray[np.bool]) -> Box | None:
    _, areas, boxes, _ = cv2.connectedComponentsWithStats(
        is_flat.astype(np.uint8), connectivity=4
    )
    widths, heights, sizes = boxes[:, 2], boxes[:, 3], boxes[:, 4]
    # Most areas are noise. Only those that fill their box like an ellipse are compared.
    share = sizes / (widths * heights * np.pi / 4)
    is_likely = (sizes >= is_flat.size * 0.0005) & (np.minimum(widths, heights) >= 12)
    is_likely &= (share > 0.85) & (share < 1.18)
    is_likely[0] = False
    for number in np.flatnonzero(is_likely):
        left, top, width, height = map(int, boxes[number, :4])
        area = areas[top : top + height, left : left + width] == number
        y, x = np.ogrid[:height, :width]
        ellipse = ((x + 0.5) * 2 / width - 1) ** 2 + (
            (y + 0.5) * 2 / height - 1
        ) ** 2 <= 1
        if (area & ellipse).sum() > 0.88 * (area | ellipse).sum():
            return left, top, width, height
    return None


def find_painted_patch(photo: NDArray) -> Box | None:
    """Some videos have an ellipse of one flat colour painted over the object.

    See https://github.com/facebookresearch/uco3d/issues/15.
    """
    small = cv2.resize(photo, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    contrast = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    strongest = contrast.max(axis=2)
    # How flat a patch is depends on how hard the video is compressed.
    for limit in (2, 4, 6):
        if box := find_flat_ellipse(strongest <= limit):
            left, top, width, height = box
            return 2 * left, 2 * top, 2 * width, 2 * height
    return None


def choose_left_out(patches: Sequence[Box | None]) -> dict[int, Box]:
    """Returns the places of the photos to leave out, each with the nearest patch.

    A patch stays for many photos in a row, and in some of them it has nearly the
    colour of the object, so that nobody can find it there.
    """
    painted = {place: patch for place, patch in enumerate(patches) if patch}
    # The patch may start one photo earlier and end one photo later.
    left_out = {place + step for place in painted for step in (-1, 0, 1)}
    for first, last in pairwise(painted):
        if last - first <= LARGEST_PATCH_DISTANCE:
            left_out.update(range(first, last))
    return {
        place: painted[min(painted, key=lambda other: abs(other - place))]
        for place in range(len(patches))
        if place in left_out
    }


def draw_left_out(name: str, photo: NDArray, patch: Box, is_painted: bool) -> NDArray:
    """Shows the photo with a frame around the patch, and the patch from close up.

    A grey frame is the place of the patch in the nearest photo that has one.
    """
    left, top, patch_width, patch_height = patch
    margin = max(patch_width, patch_height) // 2
    close_up = photo[
        max(0, top - margin) : top + patch_height + margin,
        max(0, left - margin) : left + patch_width + margin,
    ]
    framed = photo.copy()
    corner = left + patch_width, top + patch_height
    thickness = max(photo.shape) // LEFT_OUT_PIXELS + 1
    colour = (0, 0, 255) if is_painted else (160, 160, 160)
    cv2.rectangle(framed, (left, top), corner, colour, thickness)
    tile = np.zeros((LEFT_OUT_PIXELS + 16, 2 * LEFT_OUT_PIXELS, 3), np.uint8)
    for start, picture in ((0, framed), (LEFT_OUT_PIXELS, close_up)):
        scale = LEFT_OUT_PIXELS / max(picture.shape[:2])
        small = cv2.resize(
            picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        tile[: small.shape[0], start : start + small.shape[1]] = small
    bottom = 2, LEFT_OUT_PIXELS + 12
    cv2.putText(tile, name, bottom, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,) * 3)
    return tile


def save_left_out(name: str, pictures: Sequence[NDArray], photo_count: int) -> None:
    """Shows a person what the search for painted patches has thrown away."""
    folder = SCENES / "left_out/uco3d"
    if len(pictures) > photo_count / 2:
        folder /= "more_than_half"
    folder.mkdir(parents=True, exist_ok=True)
    columns = 5
    empty = [np.zeros_like(pictures[0])] * (-len(pictures) % columns)
    tiles = [*pictures, *empty]
    rows = [
        np.hstack(tiles[start : start + columns])
        for start in range(0, len(tiles), columns)
    ]
    (folder / f"{name}.jpg").write_bytes(encode(".jpg", np.vstack(rows)))


def get_roles(cameras: Sequence[Camera]) -> dict[str, Literal["train", "val"]]:
    """The source does not say which photos trained its splats, but every tenth one
    did not. docs/training-scenes.md says how we know."""
    names = sorted(camera.name for camera in cameras)
    return {name: "train" if place % 10 else "val" for place, name in enumerate(names)}


def write_object(name: str, writer: SceneWriter) -> SceneFacts:
    (scene,) = select("SELECT * FROM objects WHERE sequence_name = ?", name)
    frames = select(
        "SELECT * FROM frames WHERE sequence_name = ? ORDER BY frame_number", name
    )
    folder = f"{scene['super_category']}/{scene['category']}/{name}"
    splats = open_part("gaussian_splats", scene["splat_part"])
    splat = read_splat(lambda file: splats.read(f"{folder}/gaussian_splats/{file}"))
    # About one object in seven comes without the file that marks its own splats.
    marks = f"{folder}/gaussian_splats/fg_mask.npz"
    is_object = None
    if marks in splats.members:
        is_object = read_arrays(splats.read(marks))["arr"].reshape(-1) > 0.5
    writer.write_splat(splat, is_object)
    cameras = [parse_camera(frame) for frame in frames]
    write_cameras(writer.folder / "sparse/all", cameras)

    left_out = []
    if scene["has_photos"]:
        # The group `miscellaneous` has videos in three parts, but no splats.
        part = scene["splat_part"]
        part += 3 if part > 385 else 0
        # A few objects have several photos of the same moment, or one out of order.
        first_at = {frame["frame_timestamp"]: frame for frame in reversed(frames)}
        by_photo = {get_photo_name(frame): frame for frame in first_at.values()}
        photo_frames = sorted(
            (by_photo[photo] for photo in spread(by_photo, 150)),
            key=lambda frame: frame["frame_timestamp"],
        )
        timestamps = [frame["frame_timestamp"] for frame in photo_frames]
        video = open_part("rgb_videos", part).read(f"{folder}/rgb_video.mp4")
        masks = open_part("mask_videos", part).read(f"{folder}/mask_video.mkv")
        # The video is read twice, because later photos decide about earlier ones.
        patches = [
            find_painted_patch(photo)
            for photo in read_frames(video, timestamps, "bgr24")
        ]
        near_patch = choose_left_out(patches)
        for place, (frame, photo, mask) in enumerate(
            zip(
                photo_frames,
                read_frames(video, timestamps, "bgr24"),
                read_frames(masks, timestamps, "gray"),
                strict=True,
            )
        ):
            photo_name = get_photo_name(frame)
            if place in near_patch:
                is_painted = patches[place] is not None
                left_out.append(
                    draw_left_out(photo_name, photo, near_patch[place], is_painted)
                )
                continue
            straighten = get_straight_lens(frame).straighten
            writer.write_photo(
                photo_name,
                straighten(photo),
                camera=parse_camera(frame),
                mask=straighten(mask) > 127,
            )

    notes = [f"uCO3D calls this kind {scene['category']}"]
    if is_object is None:
        notes.append("the source does not say which splats belong to the object")
    if left_out:
        save_left_out(name, left_out, len(left_out) + len(writer.cameras))
        notes.append(
            f"{len(left_out)} photos with a painted patch or next to one are left out"
        )
    # The source turns every object upright: x_upright = scale * (x @ R + T), y is up.
    upright = np.frombuffer(scene["_alignment_R"], "<f4").reshape(3, 3)
    up_x, up_y, up_z = map(float, upright[:, 1])
    return SceneFacts(
        url="https://huggingface.co/datasets/facebook/uco3d",
        revision=REVISION,
        licence="CC BY 4.0",
        credit="uCO3D, Liu et al., CVPR 2025",
        kind="object",
        up=(up_x, up_y, up_z) if agree_with(upright[:, 1], cameras) else None,
        notes=notes,
        mask_white="object" if scene["has_photos"] else None,
        roles=get_roles(cameras),
        captions=[scene["_caption_text"], scene["_short_caption_text"]],
        scores={
            score: scene[f"_reconstruction_quality_{column}"]
            for score, column in {
                "splat": "gaussian_splats",
                "camera": "viewpoint",
                "psnr": "gaussian_splats_psnr",
                "ssim": "gaussian_splats_ssim",
                "lpips": "gaussian_splats_lpips",
            }.items()
        },
    )


@app.function()
@paid
def copy_object(name: str) -> CopiedScene | FailedScene | None:
    return copy_scene("uco3d", name, write_object)


def main(first: int | None) -> None:
    listing = Job(
        name="list-uco3d",
        work=WORK,
        note="choose the objects of uCO3D, or read the choice from the volume",
        expected_minutes=0.2,
        max_minutes=30,
        cores=1,
        memory_gib=2,
    )
    (objects,) = run_job(listing, list_objects, [()])
    counts = Counter(
        (
            scene.split,
            "bad" if scene.is_bad else "good",
            "with photos" if scene.has_photos else "without photos",
        )
        for scene in objects
    )
    for group, count in sorted(counts.items()):
        print(f"{count:5} {', '.join(group)}")
    expected = {
        scene.name: Expected(seconds=21, bytes=78e6)
        if scene.has_photos
        else Expected(seconds=4, bytes=59e6)
        for scene in objects
    }
    copy_scenes("uco3d", copy_object, expected, MACHINE, first)
