"""Proves that shared/training_scenes.py hands out what is on the volume."""

import io
import statistics
import time
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass, field, replace
from itertools import batched
from pathlib import Path
from typing import get_args

import cv2
import modal
import numpy as np

from data.camera_errors import (
    FLIPPED,
    MIN_MATCHES,
    WRONG_POSES,
    PhotoPair,
    compare_photos,
    is_clearly_worse,
    lift,
    project,
)
from data.copying import WORK
from data.judge_splats import image as gpu_image
from data.judge_splats import judge, mean_scores, purpose_of, read_with_fair_photos
from data.scene import (
    count_vertices,
    read_depth,
    read_image,
    read_mask,
    read_scene,
    read_some_rows,
    spread,
)
from data.scene_list import (
    OwnSplat,
    Scene,
    name_of,
    read_own_splats,
    read_scene_list,
)
from shared.cameras import Camera
from shared.checks import Checks
from shared.locked_scenes import LockedSceneError
from shared.modal_jobs import Job, paid, run_job
from shared.splats import POSITION, Splat, read_ply, read_ply_header
from shared.training_scenes import (
    TURNING_OBJECTS,
    DepthMap,
    Part,
    Purpose,
    ScenePhoto,
    TrainingScene,
    choose_training_scenes,
    open_training_scene,
    scene_volume,
    with_scene_lists,
)

PARTS = get_args(Part)
# The only locked scene that has a wrong photo.
LOCKED_SCENE = "uco3d/1-60711-78134"

image = with_scene_lists(
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(groups=["data"], extra_options="--no-dev")
    .uv_pip_install("pillow==13.0.0")  # as in shared/gpu_image.py
    .add_local_python_source("data", "shared")
)
app = modal.App(image=image, volumes={"/scenes": scene_volume})


@dataclass
class Findings:
    differences: list[str] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)
    decoders: list[tuple[float, int]] = field(default_factory=list)

    def add(self, other: "Findings") -> None:
        self.differences += other.differences
        self.counts += other.counts
        self.decoders += other.decoders


@dataclass(frozen=True)
class CarriedPoints:
    """How many pixels they are off in the scene file, with the reader, and with the
    reader and a mistake made on purpose."""

    recorded: float
    right: float
    mistaken: list[float]


@dataclass(frozen=True)
class SceneReading:
    name: str
    findings: Findings
    seconds: Mapping[str, float]
    carried: CarriedPoints | None


def names_in(folder: Path) -> list[str]:
    return sorted(
        (place / name).relative_to(folder).as_posix()
        for place, _, names in folder.walk()
        for name in names
    )


def compare_scene(scene: TrainingScene, row: Scene) -> Findings:
    """Compares all but the pixels with the list, `scene.json` and the folder."""
    facts = read_scene(scene.folder)
    camera_check = facts["camera_check"] or {"parts": {}}
    wrong = camera_check.get("wrong_photos", [])
    stored = names_in(scene.folder / "images")
    photos = [photo.name for photo in scene.photos]
    recording = scene.recording_cameras
    splat_count = count_vertices(scene.folder / "splat.ply")
    point_count = count_vertices(scene.folder / "points.ply")
    of_role = {
        role: [photo for photo in photos if facts["roles"].get(photo) == role]
        for role in ("train", "val")
    }
    knows_roles = row["photo_roles"] == "known"

    def is_same_pose(photo: ScenePhoto) -> bool:
        return photo.camera is not None and np.allclose(
            photo.camera.world_to_camera,
            recording[photo.name].world_to_camera,
            atol=1e-6,
        )

    statements = {
        "its photos are those in the folder without the wrong ones": photos
        == [photo for photo in stored if photo not in wrong],
        "the list, the scene file and the folder count the same photos": len(stored)
        == facts["counts"]["photos"]
        == int(row["photos"]),
        "every photo has a camera, or it is a single photo": all(
            photo.camera is not None and photo.camera.name == photo.name
            for photo in scene.photos
        )
        or (row["kind"] == "single photo" and scene.photos[0].camera is None),
        "the whole recording holds the cameras of the photos": row["kind"]
        == "single photo"
        or (len(recording) > 0 and all(map(is_same_pose, scene.photos))),
        "no wrong photo comes out": set(wrong).isdisjoint([*photos, *recording]),
        "the verdicts are those of the scene file": scene.verdicts
        == {part: found["fits"] for part, found in camera_check["parts"].items()},
        "it has the splat that the list counts": len(scene.splats) == (splat_count > 0)
        and splat_count == int(row["splats"])
        and all(count_vertices(splat.path) == splat_count for splat in scene.splats),
        "the photos and cameras of the splat have the right roles": all(
            [photo.name for photo in splat.trained_on or []] == of_role["train"]
            and [photo.name for photo in splat.fair_photos] == of_role["val"]
            and (splat.training_cameras is not None) == knows_roles
            and set(splat.training_cameras or ()) <= {*recording, *wrong}
            for splat in scene.splats
        ),
        "it has the points that the list counts": ("points" in scene.parts)
        == (point_count > 0)
        and point_count == facts["counts"]["points"] == int(row["points"]),
        "the rest is as in the scene file": all(
            getattr(scene, name) == facts[name]
            for name in ("licence", "credit", "units", "up", "notes", "defects")
        ),
    }
    return Findings(
        [f"{scene.name}: {name}" for name, holds in statements.items() if not holds],
        Counter(
            {
                "photos": len(photos),
                "splats": len(scene.splats),
                "wrong photos": len(wrong),
                "scenes with a wrong photo": bool(wrong),
                "splats with known photos": knows_roles and bool(scene.splats),
                "fair photos": len(of_role["val"]),
            }
        ),
    )


def compare_own_splats(scene: TrainingScene, rows: Sequence[OwnSplat]) -> Findings:
    """Compares our own splats with their list and the headers of their files."""
    files = {path.stem for path in (scene.folder / "splats").glob("*.json")}
    fair = [[photo.name for photo in splat.fair_photos] for splat in scene.own_splats]
    differences = []
    for splat, row in zip(scene.own_splats, rows, strict=True):
        header = read_ply_header(splat.path)
        (vertex,) = header.elements
        trained_on = {photo.name for photo in splat.trained_on or ()}
        statements = {
            "it is as the list says": (splat.name, splat.made, splat.drawing)
            == (row["splat"], row["made"], row["drawing"])
            and splat.count == vertex.count == int(row["splats"])
            and len(trained_on) == int(row["photos"])
            and all(
                f"{score:.3f}" == row[name] for name, score in splat.scores.items()
            ),
            "its file names the drawing setting": splat.drawing
            == Splat(np.empty(0, vertex.dtype), header.notes).drawing,
            "all its values are 32 bit floats": all(
                vertex.dtype[name] == np.float32 for name in vertex.dtype.names or ()
            ),
            "no photo of the scene that trained one splat judges another": all(
                trained_on.isdisjoint(photos) for photos in fair
            )
            and fair[0] == fair[-1],
        }
        differences += [
            f"{scene.name}, {splat.name}: {name}"
            for name, holds in statements.items()
            if not holds
        ]
    if files != {row["splat"] for row in rows}:
        differences.append(f"{scene.name}: the list has other splats than the folder")
    return Findings(differences, Counter({"own splats": len(rows)}))


def compare_photo(scene: TrainingScene, photo: ScenePhoto) -> Findings:
    """Compares the pixels with what OpenCV reads."""
    facts = read_scene(scene.folder)
    turns = any("the object turns" in note for note in facts["notes"])
    picture_file = scene.folder / "images" / photo.name
    wanted_picture = read_image(picture_file, cv2.IMREAD_COLOR_RGB)
    wanted_depth = read_depth(scene.folder, photo.name)
    mask = read_mask(scene.folder, photo.name)
    wanted_usable = np.ones(wanted_picture.shape[:2], bool)
    if turns and wanted_depth is not None:
        wanted_usable = wanted_depth > 0
    elif facts["mask_white"] == "keep" and mask is not None:
        wanted_usable = mask > 127

    picture, depth = photo.read_picture(), photo.read_depth()
    object_mask, usable = photo.read_object_mask(), photo.read_usable_mask()
    shows_object = facts["mask_white"] == "object" and mask is not None
    same_size = picture.shape == wanted_picture.shape
    statements = {
        "the picture has the size that OpenCV reads": same_size
        and picture.dtype == np.uint8,
        "the depth is what OpenCV reads, with a camera of its size": depth is None
        and wanted_depth is None
        or (
            depth is not None
            and wanted_depth is not None
            and depth.values.dtype == wanted_depth.dtype == np.float32
            and np.array_equal(depth.values, wanted_depth)
            and (depth.camera.height, depth.camera.width) == wanted_depth.shape
        ),
        "the mask of the object is what OpenCV reads": object_mask is None
        and not shows_object
        or (
            object_mask is not None
            and mask is not None
            and shows_object
            and np.array_equal(object_mask, mask > 127)
        ),
        "the usable pixels are what OpenCV reads": np.array_equal(
            usable, wanted_usable
        ),
    }
    apart = cv2.absdiff(picture, wanted_picture) if same_size else np.array(255)
    return Findings(
        [
            f"{scene.name}, {photo.name}: {name}"
            for name, holds in statements.items()
            if not holds
        ],
        Counter(
            {
                "pictures": 1,
                "depth maps": depth is not None,
                "masks of objects": object_mask is not None,
                "masks that hide something": not usable.all() and not turns,
                "photos of turning objects": turns,
            }
        ),
        [(float(apart.mean()), int(apart.max()))],
    )


def count_wrong_parts(scene: TrainingScene) -> int:
    """Counts the parts with the verdict `no` that come out."""
    comes_out: Mapping[Part, Callable[[], bool]] = {
        "splat": lambda: bool(scene.splats),
        "points": lambda: scene.read_points() is not None,
        "mask": lambda: any(photo.object_mask_file for photo in scene.photos),
    }
    return sum(
        comes_out[part]() for part, fits in scene.verdicts.items() if fits == "no"
    )


@app.function()
@paid
def open_scenes(names: Sequence[str], purpose: Purpose) -> Findings:
    rows = {name_of(row): row for row in read_scene_list().values()}
    own_splats = defaultdict(list)
    for row in read_own_splats().values():
        own_splats[name_of(row)].append(row)

    def open_scene(name: str) -> Findings:
        scene = open_training_scene(name, purpose, accept_wrong=PARTS)
        findings = compare_scene(scene, rows[name])
        findings.add(compare_own_splats(scene, own_splats[name]))
        findings.counts["wrong parts asked for"] = count_wrong_parts(scene)
        findings.counts["wrong parts"] = count_wrong_parts(
            open_training_scene(name, purpose)
        )
        return findings

    together = Findings()
    with ThreadPoolExecutor(8) as threads:
        for findings in threads.map(open_scene, names):
            together.add(findings)
    return together


def pick_photos(scene: TrainingScene) -> list[ScenePhoto]:
    """The middle one of the photos with a mask, and of those without one."""
    masked = {name.removesuffix(".png") for name in names_in(scene.folder / "masks")}
    with_mask = [photo for photo in scene.photos if photo.name in masked]
    without = [photo for photo in scene.photos if photo.name not in masked]
    return [group[len(group) // 2] for group in (with_mask, without) if group]


def carry(depth: DepthMap, camera: Camera, pair: PhotoPair) -> np.ndarray:
    """Returns how far the points land from where the second photo shows them."""
    height, width = depth.values.shape
    pixels = pair.first_px * [width / pair.first.width, height / pair.first.height]
    columns, rows = pixels.astype(int).T
    distance = depth.values[rows, columns]
    landed, _ = project(lift(pixels, distance, camera), pair.second)
    return np.linalg.norm(landed - pair.second_px, axis=1)[distance > 0]


def carry_points(scene: TrainingScene) -> CarriedPoints:
    """Takes the same pairs of photos and the same median as `camera_check`."""
    facts = read_scene(scene.folder)
    photos = {photo.name: photo for photo in scene.photos}
    compared = compare_photos(
        scene.folder, facts, [photo.camera for photo in scene.photos if photo.camera]
    )
    medians = defaultdict(list)
    for pair in compared.without_doubtful(compared.all_pairs):
        depth = photos[pair.first.name].read_depth()
        if depth is None:
            continue
        turned = WRONG_POSES[FLIPPED](depth.camera.world_to_camera)
        cameras = {
            "right": depth.camera,
            "turned axes": replace(depth.camera, world_to_camera=turned),
        }
        if depth.camera.width != pair.first.width:
            cameras["camera of the photo"] = pair.first
        for name, camera in cameras.items():
            errors = carry(depth, camera, pair)
            if len(errors) >= MIN_MATCHES:
                medians[name].append(np.median(errors))
    right, *mistaken = (float(np.median(found)) for found in medians.values())
    recorded = facts["camera_check"]["parts"]["depth"]["error_px"]
    return CarriedPoints(recorded, right, mistaken)


@app.function()
@paid
def read_whole_scene(name: str) -> SceneReading:
    """Measures the first time that each part is read, then compares the parts."""
    findings = Findings()
    seconds = {}

    def clock[T](what: str, read: Callable[[], T]) -> T:
        started = time.perf_counter()
        part = read()
        seconds[what] = time.perf_counter() - started
        return part

    scene = clock(
        "scene", lambda: open_training_scene(name, "train", accept_wrong=PARTS)
    )
    photos = clock("all cameras", lambda: scene.photos)
    if photos:
        clock("one picture", photos[0].read_picture)
        if "depth" in scene.parts:
            clock("one depth map", photos[0].read_depth)
    if scene.splats:
        clock("splat", lambda: read_ply(scene.splats[0].path))
    if "points" in scene.parts:
        points = clock("3D points", scene.read_points)
        wanted = read_some_rows(scene.folder / "points.ply", max_rows=10**9)
        colours = wanted.columns(("red", "green", "blue"))
        if (
            points is None
            or not np.array_equal(points["position"], wanted.columns(POSITION))
            or not np.array_equal(points["colour"], colours)
        ):
            findings.differences.append(f"{name}: the 3D points are not in the file")
    for photo in pick_photos(scene):
        findings.add(compare_photo(scene, photo))
    carried = carry_points(scene) if "depth" in scene.parts else None
    return SceneReading(name, findings, seconds, carried)


@app.function(image=gpu_image)
@paid
def draw_again(names: Sequence[str]) -> dict[str, tuple[float, float, float]]:
    """Returns the stored PSNR of each splat, the one of its file, and the one with
    the drawing setting that it was not trained with."""
    found = {}
    for name in names:
        scene = open_training_scene(name, purpose_of(name))
        for finished in [*scene.splats, *scene.own_splats]:
            splat, photos = read_with_fair_photos(finished)
            other = "classic" if finished.drawing == "antialiased" else "antialiased"
            again, wrong = (
                mean_scores(judge(drawn, photos)[0])["psnr"]
                for drawn in (splat, splat.with_drawing(other))
            )
            label = f"{name} {finished.name}, {finished.drawing}"
            found[label] = (finished.scores["psnr"], again, wrong)
    return found


def sentence_of(ask: Callable[[], object]) -> str:
    try:
        ask()
    except (LockedSceneError, LookupError) as error:
        return str(error)
    return "NOT REFUSED"


def check_choice(checks: Checks, rows: Mapping[str, Scene]) -> None:
    for purpose in ("train", "val"):
        wanted = sorted(name for name, row in rows.items() if row["split"] == purpose)
        checks.expect(
            choose_training_scenes(purpose) == wanted,
            f"{purpose}: all {len(wanted):,} scenes come out, in the order of names",
        )
        for part in PARTS:
            has_part = [
                name
                for name in wanted
                if rows[name][f"{part}_fit"]
                and (part != "cameras" or rows[name]["photos"] != "0")
            ]
            right = [name for name in has_part if rows[name][f"{part}_fit"] != "no"]
            wrong = len(has_part) - len(right)
            with redirect_stdout(io.StringIO()) as said:
                chosen = choose_training_scenes(purpose, needs=[part])
                accepted = choose_training_scenes(
                    purpose, needs=[part], accept_wrong=[part]
                )
            checks.expect(
                chosen == right
                and accepted == has_part
                and f"Left out: {wrong} with" in said.getvalue().splitlines()[0],
                f"{purpose}, {part}: {len(right):,} scenes, and the call says that it "
                f"left out {wrong}",
            )
    first, again, other = (
        choose_training_scenes("train", needs=["cameras"], count=50, seed=seed)
        for seed in (0, 0, 1)
    )
    more = choose_training_scenes("train", needs=["cameras"], count=100)
    checks.expect(
        first == again and first != other and set(first) < set(more),
        "a share of 50 is the same 50 again, 50 others with another seed, and a part "
        "of the share of 100",
    )


def check_refusals(checks: Checks, rows: Mapping[str, Scene]) -> None:
    for name in ("mipnerf360/garden", "uco3d/not-there", LOCKED_SCENE):
        sentence = sentence_of(lambda name=name: open_training_scene(name, "train"))
        checks.expect(sentence.startswith(name), sentence)
    locked = [name for name, row in rows.items() if row["split"] == "locked"]
    opened = [
        name
        for name in locked
        for purpose in ("train", "val")
        if sentence_of(
            lambda name=name, purpose=purpose: open_training_scene(name, purpose)
        )
        == "NOT REFUSED"
    ]
    checks.expect(
        not opened,
        f"none of the {len(locked)} locked scenes opens for train or for val",
    )


def check_all_scenes(checks: Checks, rows: Mapping[str, Scene]) -> None:
    inputs = [
        (names, purpose)
        for purpose in ("train", "val")
        for names in batched(choose_training_scenes(purpose), 200)
    ]
    wrong_parts = sum(
        rows[name][f"{part}_fit"] == "no"
        for names, _ in inputs
        for name in names
        for part in PARTS
    )
    # Every file that a container touches for the first time costs it 10 to 40 ms of
    # processor time, and more threads or cores do not help. More containers do.
    job = Job(
        name="open-scenes",
        work=WORK,
        note="opens every scene of train and val with the shared reader",
        expected_minutes=2,
        max_minutes=9,
        cores=1,
        memory_gib=2,
        containers=6,
    )
    answers = run_job(job, open_scenes, [*inputs, ((LOCKED_SCENE,), "final table")])
    together = Findings()
    for findings in answers:
        together.add(findings)
    counts = together.counts
    checks.expect(
        not together.differences,
        f"{sum(len(names) for names, _ in inputs):,} scenes and one locked one with "
        f"its own word are as the list and their scene files say: {counts['photos']:,} "
        f"photos, {counts['splats']:,} splats, {counts['splats with known photos']} of "
        f"them with {counts['fair photos']:,} fair photos, and {counts['own splats']} "
        f"splats of our own"
        + "".join(f"\n       {name}" for name in together.differences[:20]),
    )
    checks.expect(
        (counts["wrong photos"], counts["scenes with a wrong photo"]) == (9, 7),
        f"{counts['wrong photos']} wrong photos in "
        f"{counts['scenes with a wrong photo']} scenes, none of them comes out",
    )
    checks.expect(
        (counts["wrong parts"], counts["wrong parts asked for"]) == (0, wrong_parts),
        f"{counts['wrong parts asked for']} parts with the verdict no come out for "
        f"somebody who asks for them, and {counts['wrong parts']} for everybody else",
    )


def check_some_scenes(checks: Checks, rows: Mapping[str, Scene]) -> None:
    names = set(choose_training_scenes("train", needs=["mask"], count=6))
    for source in sorted({row["source"] for row in rows.values()}):
        names.update(choose_training_scenes("train", sources=[source], count=6))
    for place in TURNING_OBJECTS:
        if rows[f"blendedmvs/{place}"]["split"] == "train":
            names.add(f"blendedmvs/{place}")
    job = Job(
        name="read-scenes",
        work=WORK,
        note="compares what the shared reader reads with OpenCV, and its speed",
        expected_minutes=1.5,
        max_minutes=6,
        memory_gib=4,
        containers=4,
    )
    scenes = run_job(job, read_whole_scene, [(name,) for name in sorted(names)])
    together = Findings()
    with_depth = defaultdict(list)
    for scene in scenes:
        together.add(scene.findings)
        if scene.carried:
            with_depth[scene.name.split("/")[0]].append(scene.carried)
    counts = together.counts
    compared = (
        "depth maps",
        "masks of objects",
        "masks that hide something",
        "photos of turning objects",
    )
    checks.expect(
        not together.differences and all(counts[name] for name in compared),
        f"{len(names)} scenes have the same bits as with OpenCV: "
        + ", ".join(f"{counts[name]} {name}" for name in compared)
        + "".join(f"\n       {name}" for name in together.differences[:20]),
    )
    mean, largest = map(max, zip(*together.decoders, strict=True))
    checks.expect(
        mean < 1,
        f"{counts['pictures']} pictures are at most {mean:.3f} of 255 away from "
        f"OpenCV on average, and one value at most {largest}",
    )
    for source, carried in with_depth.items():
        checks.expect(
            all(
                not is_clearly_worse(points.right, than=points.recorded)
                and all(
                    is_clearly_worse(px, than=points.right) for px in points.mistaken
                )
                for points in carried
            ),
            f"{source}: points carried to the next photo are off by at most "
            f"{max(points.right for points in carried):.2f} px, by "
            f"{max(points.recorded for points in carried):.2f} px in the scene files, "
            f"and with a mistake made on purpose by at least "
            f"{min(min(points.mistaken) for points in carried):.0f} px "
            f"({len(carried)} scenes)",
        )
    for part in dict.fromkeys(part for scene in scenes for part in scene.seconds):
        found = [scene.seconds[part] for scene in scenes if part in scene.seconds]
        print(
            f"{part}: {statistics.median(found):.3f} s, at most {max(found):.3f} s "
            f"({len(found)} scenes)"
        )


def check_some_splats(checks: Checks) -> None:
    drawing = {name_of(splat): splat["drawing"] for splat in read_own_splats().values()}
    names = choose_training_scenes("train", needs=["own splats"])
    antialiased = [name for name in names if drawing[name] == "antialiased"]
    classic = [name for name in names if drawing[name] == "classic"]
    shown = [*spread(antialiased, 3), *spread(classic, 5)]
    job = Job(
        name="draw-again",
        work=WORK,
        note="draws some splats of the shared reader and compares the PSNR",
        expected_minutes=3,
        max_minutes=8,
        gpu="T4",
        memory_gib=8,
    )
    (found,) = run_job(job, draw_again, [(shown,)])
    apart = max(abs(stored - again) for stored, again, _ in found.values())
    checks.expect(
        apart < 0.01,
        f"{len(found)} splats have the stored PSNR again when they are read and drawn, "
        f"at most {apart:.4f} dB apart",
    )
    good = {label: psnr for label, psnr in found.items() if " good, " in label}
    gain = {label: again - wrong for label, (_, again, wrong) in good.items()}
    checks.expect(
        min(gain.values()) > 0,
        "each good splat of ours is better with the drawing setting of its file than "
        "with the other one: " + ", ".join(f"{k}: {v:.2f} dB" for k, v in gain.items()),
    )


def main() -> None:
    ArgumentParser(description=__doc__).parse_args()
    checks = Checks()
    rows = {name_of(row): row for row in read_scene_list().values()}
    check_choice(checks, rows)
    check_refusals(checks, rows)
    check_all_scenes(checks, rows)
    check_some_scenes(checks, rows)
    check_some_splats(checks)
    checks.finish()
