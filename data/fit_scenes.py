"""Fits our own good and bad splats to the photos of the training scenes."""

import json
import logging
import math
import time
from argparse import ArgumentParser
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
from itertools import cycle, islice
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import modal
import numpy as np

from data.copying import SCENES, WORK, volume
from data.judge_splats import image, judge, mean_scores, purpose_of
from data.scene import spread
from data.scene_list import MOST_DEAD_SHARE
from shared.modal_jobs import Job, paid, run_job
from shared.training_scenes import (
    TURNING_OBJECTS,
    choose_training_scenes,
    open_training_scene,
    read_training_list,
)

MOST_JUDGES = 25
PHOTOS_WITH_START_POINTS = 200
FITS_AT_ONCE = 2
# With fewer photos of a place even the good splat has holes.
FEWEST_PHOTOS = 40
# Which splats pay for their size and opacity in each step, see context/DECISIONS.md.
RULE = "shown pay"
# Below it gsplat calls a splat dead and moves it to another place.
DEAD_OPACITY = 0.005
# Objects that the camera went around: three in train, three locked.
CIRCLES = (
    "uco3d/193-5947-21796",
    "uco3d/40-61012-65840",
    "uco3d/54-82948-21343",
    "uco3d/597-89874-34075",
    "uco3d/614-63972-96131",
    "uco3d/94-70024-96907",
)
# Postshot trains like this by default, so many files of users look like that.
ANTIALIASED = (
    "blendedmvs/58eaf1513353456af3a1682a",
    "blendedmvs/59056e6760bb961de55f3501",
    "blendedmvs/5ba19a8a360c7c30c1c169df",
    "blendedmvs/5bea87f4abd34c35e1860ab5",
    "blendedmvs/5bf03590d4392319481971dc",
    "ppisp/struktur28_auto",
    "tartanair/AmericanDiner_P002",
    "tartanair/AmericanDiner_P004",
    "tartanair/Hospital_P009",
    "tartanair/JapaneseAlley_P004",
    "tartanair/Restaurant_P007",
)
# Even their good splat shows blobs and smears in most views.
TOO_HARD = (
    "blendedmvs/5947719bf1b45630bd096665",
    "blendedmvs/5947b62af1b45630bd0c2a02",
    "tartanair/SeasonalForestSpring_P002",
)
logger = logging.getLogger(__name__)

app = modal.App(image=image)
with image.imports():
    import cv2
    import torch

    from data.bad_photos import (
        around,
        middle_of_views,
        near_one_another,
        stand_and_look,
        with_motion_blur,
        with_thing,
        with_too_little_light,
        with_wrong_camera,
    )
    from data.camera_errors import is_in_frame, lift, project
    from data.scene import encode
    from shared.fitting import Fit, FitPhoto, photo_loss, splat_from_points
    from shared.splats import Splat, write_ply


@dataclass(frozen=True)
class Settings:
    steps: int
    max_splats: int
    start_points: int
    drawing: str


@dataclass(frozen=True)
class Taken:
    """The photos that a splat is fitted to, and what is wrong with them."""

    photos: "list[FitPhoto]"
    flaw: str = ""
    points_of_things: Sequence[tuple[np.ndarray, np.ndarray]] = ()


@dataclass(frozen=True)
class OwnSplat:
    splat: "Splat"
    facts: dict[str, Any]
    strip: bytes


class Place:
    """A training scene with all its photos in memory, for all its splats."""

    def __init__(self, name: str) -> None:
        self.scene = open_training_scene(name, purpose_of(name))
        photos = {photo.name: photo for photo in self.scene.photos if photo.camera}
        with ThreadPoolExecutor(16) as threads:
            pictures = threads.map(lambda photo: photo.read_picture(), photos.values())
            self.photos = {
                photo.name: FitPhoto(picture, photo.camera)
                for photo, picture in zip(photos.values(), pictures, strict=True)
                if photo.camera
            }
        self.judges = spread(list(photos)[::8], MOST_JUDGES)
        self.others = [
            photo for name, photo in self.photos.items() if name not in self.judges
        ]

    @cached_property
    def distance(self) -> float:
        """How far away the things in the photos typically are."""
        depths = self.read_depths([photo.camera.name for photo in self.others][::9])
        if depths:
            return float(np.median([np.median(depth[depth > 0]) for depth in depths]))
        stands, _ = stand_and_look(self.others)
        apart = np.linalg.norm(stands - middle_of_views(self.others), axis=1)
        return float(np.median(apart))

    def read_depths(self, names: Sequence[str]) -> list[np.ndarray]:
        by_name = {photo.name: photo for photo in self.scene.photos}
        with ThreadPoolExecutor(16) as threads:
            maps = threads.map(lambda name: by_name[name].read_depth(), names)
            return [depth.values for depth in maps if depth]


def take_most(place: Place, random: np.random.Generator) -> Taken:
    return Taken(place.others)


def take_narrow_part(place: Place, random: np.random.Generator) -> Taken:
    count = int(np.clip(0.15 * len(place.others), 6, 24))
    photos = near_one_another(place.others, count, random)
    return Taken(photos, "all from a narrow part of the path")


def take_few(place: Place, random: np.random.Generator) -> Taken:
    most = max(6, min(16, len(place.others) // 3))
    names = [photo.camera.name for photo in place.others]
    chosen = spread(names, int(random.integers(6, most + 1)))
    return Taken([place.photos[name] for name in chosen], "spread over the path")


def take_with_wrong_cameras(place: Place, random: np.random.Generator) -> Taken:
    distance = place.distance
    photos = [with_wrong_camera(photo, 2, distance, random) for photo in place.others]
    return Taken(photos, "with cameras that are off by about 3 pixels")


def take_blurred(place: Place, random: np.random.Generator) -> Taken:
    photos = [
        with_motion_blur(photo, random.uniform(6, 18), random) for photo in place.others
    ]
    return Taken(photos, "with a motion blur of 6 to 18 pixels")


def take_dark(place: Place, random: np.random.Generator) -> Taken:
    photos = [
        with_too_little_light(photo, random.uniform(0, 3)) for photo in place.others
    ]
    return Taken(photos, "up to 3 stops too dark and full of noise")


def take_with_moving_thing(place: Place, random: np.random.Generator) -> Taken:
    """Lets an object pass through the place twelve times, each time before the eyes
    of a few neighbouring photos."""
    purpose = purpose_of(place.scene.name)
    (name,) = choose_training_scenes(
        purpose,
        sources=["uco3d"],
        needs=["mask"],
        count=1,
        seed=int(random.integers(2**31)),
    )
    views = cycle(open_training_scene(name, purpose).photos)
    photos = {photo.camera.name: photo for photo in place.others}
    changed, points = set(), []
    for _ in range(12):
        near = near_one_another(place.others, max(3, len(photos) // 15), random)
        camera = near[len(near) // 2].camera
        depths = [depth[depth > 0] for depth in place.read_depths([camera.name])]
        away = min([place.distance, *map(np.median, depths)]) / 2
        size = 0.4 * away * camera.height / camera.focal[1]
        middle = np.array([[camera.width / 2, camera.height / 2]])
        (start,) = lift(middle, np.array([away]), camera)
        steps = (
            np.linspace(-1, 1, len(near))[:, None]
            * size
            * camera.world_to_camera[0, :3]
        )
        for photo, step, view in zip(near, steps, views, strict=False):
            seen_in = photos[photo.camera.name]
            shown, is_thing = with_thing(seen_in, view, start + step, size)
            rows, columns = np.nonzero(is_thing)
            if not len(rows):
                continue
            picks = random.integers(len(rows), size=300)
            pixels = np.column_stack([columns, rows])[picks]
            _, depth = project((start + step)[None], photo.camera)
            points.append(
                (
                    lift(pixels, np.repeat(depth, len(picks)), photo.camera),
                    shown.picture[rows[picks], columns[picks]],
                )
            )
            photos[photo.camera.name] = shown
            changed.add(photo.camera.name)
    return Taken(
        [*photos.values()],
        f"{len(changed)} of them with the object of {name} moving through",
        points,
    )


def take_third(place: Place, *, front: bool) -> Taken:
    names = list(place.photos)
    degrees = around(list(place.photos.values()), place.scene.up or [0, 1, 0])
    in_third = degrees <= 60 if front else degrees >= 120
    chosen = [name for name, wanted in zip(names, in_third, strict=True) if wanted]
    side = "front" if front else "back"
    return Taken(
        [place.photos[name] for name in chosen if name not in place.judges],
        f"all from the {side} third of the circle",
    )


WAYS: dict[str, Callable[[Place, np.random.Generator], Taken]] = {
    "good": take_most,
    "narrow": take_narrow_part,
    "few": take_few,
    "cameras": take_with_wrong_cameras,
    "blurred": take_blurred,
    "dark": take_dark,
    "moving": take_with_moving_thing,
    "front": lambda place, random: take_third(place, front=True),
    "back": lambda place, random: take_third(place, front=False),
}


def find_start_points(
    place: Place, photos: "Sequence[FitPhoto]", count: int, random: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Uses only what the photos of this splat show.

    Pixels without a depth get one by chance, because their surface can be anywhere.
    """
    points = place.scene.read_points()
    if points is not None:
        seen = np.zeros(len(points), bool)
        for photo in photos:
            pixels, depth = project(points["position"].astype(float), photo.camera)
            seen |= is_in_frame(pixels, depth, photo.camera)
        return points["position"][seen], points["colour"][seen]

    picks = np.linspace(0, len(photos) - 1, min(len(photos), PHOTOS_WITH_START_POINTS))
    chosen = [photos[pick] for pick in picks.round().astype(int)]
    depths = place.read_depths([photo.camera.name for photo in chosen])
    distance = place.distance
    nearest = distance if depths else distance / 2
    positions, colours = [], []
    for index, photo in enumerate(chosen):
        camera = photo.camera
        pixels = random.random((count // len(chosen), 2))
        pixels *= [camera.width, camera.height]
        guess = np.exp(random.uniform(*np.log([nearest, 10 * distance]), len(pixels)))
        depth = guess
        if depths:
            lines, across = depths[index].shape
            spots = pixels * [across / camera.width, lines / camera.height]
            columns, rows = spots.astype(int).T
            known = depths[index][rows, columns]
            depth = np.where(known > 0, known.clip(max=30 * distance), guess)
        positions.append(lift(pixels, depth, camera))
        columns, rows = pixels.astype(int).T
        colours.append(photo.picture[rows, columns])
    return np.concatenate(positions), np.concatenate(colours)


def draw_strip(
    photos: "Mapping[str, FitPhoto]",
    drawn: Mapping[str, np.ndarray],
    names: Sequence[str],
) -> bytes:
    """Shows the photos above and the splat below them, at half the size."""
    columns = [np.vstack([photos[name].picture, drawn[name]]) for name in names]
    lowest = min(column.shape[0] for column in columns)
    strip = np.hstack([column[:lowest] for column in columns])[..., ::-1]
    small = cv2.resize(strip, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return encode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])


def train_and_watch(fit: "Fit", photos: "Sequence[FitPhoto]") -> list[float]:
    """Returns the mean loss of these photos after every 500 steps."""
    losses = []
    while fit.step < fit.steps:
        fit.train(until=fit.step + 500)
        with torch.no_grad():
            found = [photo_loss(fit.draw(photo.camera)[0], photo) for photo in photos]
        losses.append(torch.stack(found).mean().item())
    return losses


def fell_apart(facts: Mapping[str, Any]) -> bool:
    """Whether the routine broke this splat, and not a flaw of its photos."""
    dead, losses = facts["dead_splats"], facts["losses"]
    return dead > MOST_DEAD_SHARE * facts["splats"] or losses[-1] > 1.05 * min(losses)


def fit_splat(place: Place, way: str, settings: Settings) -> OwnSplat:
    started = time.monotonic()
    digest = sha256(f"{place.scene.name} {way}".encode()).digest()
    random = np.random.default_rng(int.from_bytes(digest[:8]))
    torch.manual_seed(int.from_bytes(digest[:4]))
    taken = WAYS[way](place, random)
    points = find_start_points(place, taken.photos, settings.start_points, random)
    positions, colours = zip(points, *taken.points_of_things, strict=True)
    start = splat_from_points(
        np.concatenate(positions), np.concatenate(colours), settings.max_splats
    )
    ready = time.monotonic()

    fit = Fit(
        taken.photos,
        start.with_drawing(settings.drawing),
        steps=settings.steps,
        max_splats=settings.max_splats,
    )
    watched = taken.photos[:: math.ceil(len(taken.photos) / 8)]
    losses = train_and_watch(fit, watched)
    splat = fit.splat()
    fitted = time.monotonic()

    judges = {name: place.photos[name] for name in place.judges}
    scores, drawn = judge(splat, judges)
    judged = time.monotonic()
    worst = min(scores, key=lambda name: scores[name]["psnr"])
    shown = [*spread(place.judges, 4)[1:3], worst]

    made = f"from {len(taken.photos)} of {len(place.photos)} photos"
    facts = {
        "made": f"{made}, {taken.flaw}" if taken.flaw else made,
        "splats": len(splat),
        "dead_splats": int((fit.trained["opacities"].sigmoid() < DEAD_OPACITY).sum()),
        "rule": RULE,
        **asdict(settings),
        "scores": mean_scores(scores),
        "trained_on": [photo.camera.name for photo in taken.photos],
        "fair_photos": scores,
        "strip": shown,
        "losses": losses,
        "seconds": {
            "start": ready - started,
            "fit": fitted - ready,
            "judge": judged - fitted,
        },
        "memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    return OwnSplat(splat, facts, draw_strip(judges, drawn, shown))


def keep(folder: Path, way: str, own: OwnSplat) -> None:
    """Writes the facts last, so a splat without them is not finished."""
    folder.mkdir(exist_ok=True)
    write_ply(folder / f"{way}.ply", own.splat)
    (folder / f"{way}.jpg").write_bytes(own.strip)
    unfinished = folder / f"{way}.json.new"
    unfinished.write_text(json.dumps(own.facts, indent=1), "utf-8")
    unfinished.replace(folder / f"{way}.json")


def fit_scene(name: str, ways: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Runs in a process of its own. Leaves out the splats that are finished."""
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = SCENES / name / "splats"
    missing = [way for way in ways if not (folder / f"{way}.json").exists()]
    if not missing:
        return {}
    started = time.monotonic()
    place = Place(name)
    print(f"{name}: read in {time.monotonic() - started:.1f} s", flush=True)
    facts = {}
    for way in missing:
        own = fit_splat(place, way, choose_settings(name, way))
        if not fell_apart(own.facts):
            keep(folder, way, own)
        facts[way] = own.facts
    return facts


def plan_splats() -> dict[str, list[str]]:
    """Returns the splats of each scene, the scenes that we need most first."""
    rows = read_training_list()

    def is_planned(name: str) -> bool:
        source, scene = name.split("/")
        if source == "ppisp":
            # The other scenes mix photos of different brightness.
            return scene.endswith("_auto")
        return (
            source in ("blendedmvs", "tartanair")
            and scene not in TURNING_OBJECTS
            and int(rows[name]["photos"]) >= FEWEST_PHOTOS
        )

    def importance(name: str) -> tuple[bool, bool, bool]:
        row = rows[name]
        return (
            row["source"] == "blendedmvs",
            row["split"] == "train",
            row["kind"] == "object",
        )

    plan = {name: ["good", "front", "back"] for name in CIRCLES}
    flaws = cycle(["cameras", "blurred", "dark", "moving"])
    for name in sorted(filter(is_planned, rows), key=importance):
        plan[name] = ["good", "narrow"]
        if rows[name]["kind"] == "room" or rows[name]["split"] != "train":
            plan[name] += ["few", next(flaws)]
    return {name: ways for name, ways in plan.items() if name not in TOO_HARD}


def choose_settings(name: str, way: str) -> Settings:
    drawing = "antialiased" if name in ANTIALIASED else "classic"
    if way == "narrow":
        return Settings(1000, 150_000, 10_000, drawing)
    if way in ("few", "front", "back"):
        return Settings(2000, 150_000, 10_000, drawing)
    return Settings(4000, 300_000, 300_000, drawing)


def expect_seconds(name: str, ways: Sequence[str]) -> float:
    """On an A10 that this scene has for itself."""
    steps = sum(choose_settings(name, way).steps for way in ways)
    return 5 + 2 * len(ways) + steps / 150


@app.function(volumes={str(SCENES): volume})
@paid
def fit_scenes(
    plan: Mapping[str, Sequence[str]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    finished, failed = {}, {}
    with ProcessPoolExecutor(FITS_AT_ONCE, mp_context=get_context("spawn")) as pool:
        running = {
            pool.submit(fit_scene, name, ways): name for name, ways in plan.items()
        }
        for future in as_completed(running):
            name = running[future]
            try:
                finished[name] = future.result()
            except Exception as error:
                logger.exception("%s failed", name)
                failed[name] = f"{type(error).__name__}: {error}"
            volume.commit()
    return finished, failed


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", help="only these of the planned ones")
    parser.add_argument("--containers", type=int, default=4)
    options = parser.parse_args()
    plan = plan_splats()
    if options.scenes:
        plan = {name: plan[name] for name in options.scenes}
    containers = range(options.containers)
    shares = [dict(islice(plan.items(), i, None, len(containers))) for i in containers]
    minutes = (
        1 + max(sum(map(expect_seconds, *zip(*share.items()))) for share in shares) / 60
    )
    job = Job(
        name="fit-scenes",
        work=WORK,
        note=f"our own splats of {len(plan)} training scenes",
        expected_minutes=minutes,
        max_minutes=2 + 1.2 * minutes,
        gpu="A10",
        cores=FITS_AT_ONCE,
        memory_gib=10,
        containers=options.containers,
    )
    answers = run_job(job, fit_scenes, [(share,) for share in shares])
    for finished, failed in answers:
        for name, splats in finished.items():
            for way, facts in splats.items():
                verdict = "FELL APART and is not kept" if fell_apart(facts) else "kept"
                dead = f"{facts['dead_splats']} dead splats"
                print(name, way, verdict, facts["made"], dead, facts["scores"])
        for name, reason in failed.items():
            print(f"{name} FAILED: {reason}")
