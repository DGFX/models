import csv
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from hashlib import sha256
from pathlib import Path
from typing import Literal, get_args

import modal
import numpy as np

from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.locked_scenes import SCENE_LIST as TEST_LIST
from shared.locked_scenes import LockedSceneError, refuse_test_scenes
from shared.splats import read_ply_header

TRAINING_LIST = TEST_LIST.with_name("scenes.csv")
OWN_SPLATS = TEST_LIST.with_name("splats.csv")
SPLITS = {"train": "train", "val": "val", "final table": "locked"}
TURNING_OBJECTS = (
    "5a7d3db14989e929563eb153",
    "5a8aa0fab18050187cbe060e",
    "5a969eea91dfc339a9a3ad2c",
    "5ab8b8e029f5351f7f2ccf59",
    "5ae2e9c5fe405c5076abc6b2",
    "5b21e18c58e2823a67a10dd8",
    "5bcf979a6d5f586b95c258cd",
    "5beb6e66abd34c35e18e66b9",
    "5c189f2326173c3a09ed7ef3",
)

Purpose = Literal["train", "val", "final table"]
Part = Literal["cameras", "depth", "splat", "points", "mask", "up"]
Need = Literal[Part, "own splats"]

scene_volume = modal.Volume.from_name("dgfx-models-training-scenes").with_mount_options(
    read_only=True
)


@dataclass(frozen=True)
class DepthMap:
    values: np.ndarray
    camera: Camera


@dataclass(frozen=True, eq=False)
class ScenePhoto:
    name: str
    camera: Camera | None
    picture_file: Path
    depth_file: Path | None
    object_mask_file: Path | None
    usable_mask_file: Path | None

    def read_picture(self) -> np.ndarray:
        return read_pixels(self.picture_file, "RGB")

    def read_depth(self) -> DepthMap | None:
        if self.depth_file is None or self.camera is None:
            return None
        values = read_pixels(self.depth_file, "F")
        height, width = values.shape
        return DepthMap(values, self.camera.resized(width, height))

    def read_object_mask(self) -> np.ndarray | None:
        if self.object_mask_file is None:
            return None
        return read_pixels(self.object_mask_file, "L") > 0

    def read_usable_mask(self) -> np.ndarray:
        if self.usable_mask_file and self.usable_mask_file.exists():
            return read_pixels(self.usable_mask_file, "F") > 0
        if self.camera:
            return np.ones((self.camera.height, self.camera.width), bool)
        return np.ones(self.read_picture().shape[:2], bool)


@dataclass(frozen=True, eq=False)
class FinishedSplat:
    name: str
    path: Path
    made: str
    drawing: str
    count: int
    training_cameras: list[str] | None
    trained_on: list[ScenePhoto] | None
    fair_photos: list[ScenePhoto]
    scores: Mapping[str, float]


@dataclass(frozen=True)
class TrainingScene:
    name: str
    folder: Path
    licence: str
    credit: str
    units: Literal["metres", "unknown"]
    up: list[float] | None
    notes: list[str]
    defects: list[str]
    verdicts: dict[Part, str]
    parts: set[Part]
    wrong_photos: list[str]
    roles: dict[str, str]
    mask_white: Literal["object", "keep"] | None
    splat_count: int
    splat_scores: Mapping[str, float]
    own_splat_names: list[str]

    @cached_property
    def photos(self) -> list[ScenePhoto]:
        cameras = self.read_cameras("0")

        def describe(name: str) -> ScenePhoto:
            depth = self.folder / "depth" / f"{name}.tif"
            mask = self.folder / "masks" / f"{name}.png"
            hides_something = mask if self.mask_white == "keep" else None
            turns = self.folder.name in TURNING_OBJECTS
            return ScenePhoto(
                name=name,
                camera=cameras.get(name),
                picture_file=self.folder / "images" / name,
                depth_file=depth if "depth" in self.parts else None,
                object_mask_file=mask if "mask" in self.parts else None,
                usable_mask_file=depth if turns else hides_something,
            )

        images = self.folder / "images"
        names = sorted(
            path.relative_to(images).as_posix() for path in images.rglob("*.jpg")
        )
        return [describe(name) for name in names if name not in self.wrong_photos]

    @cached_property
    def splats(self) -> list[FinishedSplat]:
        """The splat that came with the scene, or nothing."""

        def used_for(role: str) -> list[ScenePhoto]:
            return [
                photo for photo in self.photos if self.roles.get(photo.name) == role
            ]

        if "splat" not in self.parts:
            return []
        trained_it = [name for name, role in self.roles.items() if role == "train"]
        return [
            FinishedSplat(
                name="source",
                path=self.folder / "splat.ply",
                made="came with the scene",
                drawing="classic",
                count=self.splat_count,
                training_cameras=trained_it or None,
                trained_on=used_for("train") or None,
                fair_photos=used_for("val"),
                scores=self.splat_scores,
            )
        ]

    @cached_property
    def own_splats(self) -> list[FinishedSplat]:
        """The splats that we fitted to the photos of the scene, the good one first."""
        photos = {photo.name: photo for photo in self.photos}

        def read(name: str) -> FinishedSplat:
            path = self.folder / "splats" / f"{name}.ply"
            facts = json.loads(path.with_suffix(".json").read_bytes())
            return FinishedSplat(
                name=name,
                path=path,
                made=facts["made"],
                drawing=facts["drawing"],
                count=facts["splats"],
                training_cameras=facts["trained_on"],
                trained_on=[photos[photo] for photo in facts["trained_on"]],
                fair_photos=[photos[photo] for photo in facts["fair_photos"]],
                scores=facts["scores"],
            )

        return [read(name) for name in self.own_splat_names]

    @cached_property
    def recording_cameras(self) -> dict[str, Camera]:
        return self.read_cameras("all") or self.read_cameras("0")

    def read_cameras(self, model: str) -> dict[str, Camera]:
        folder = self.folder / "sparse" / model
        if not folder.exists():
            return {}
        cameras = pinhole_cameras(read_colmap(folder))
        return {
            name: cameras[name]
            for name in sorted(cameras)
            if name not in self.wrong_photos
        }

    def read_points(self) -> np.ndarray | None:
        if "points" not in self.parts:
            return None
        path = self.folder / "points.ply"
        point = np.dtype([("position", "<f4", 3), ("colour", "u1", 3)])
        return np.fromfile(path, point, offset=read_ply_header(path).size)


def read_pixels(path: Path, mode: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as picture:
        return np.array(picture.convert(mode))


def with_scene_lists(image: modal.Image) -> modal.Image:
    for path in (TRAINING_LIST, OWN_SPLATS, TEST_LIST):
        image = image.add_local_file(path, f"/root/data/{path.name}")
    return image


@cache
def read_training_list() -> dict[str, dict[str, str]]:
    with TRAINING_LIST.open(newline="") as table:
        return {f"{row['source']}/{row['scene']}": row for row in csv.DictReader(table)}


@cache
def read_own_splat_names() -> Mapping[str, list[str]]:
    names = defaultdict[str, list[str]](list)
    with OWN_SPLATS.open(newline="") as table:
        for row in csv.DictReader(table):
            names[f"{row['source']}/{row['scene']}"].append(row["splat"])
    return names


def refuse_unknown(asked: Collection[str], known: Collection[str]) -> None:
    for word in asked:
        if word not in known:
            raise LookupError(f"{word!r} is none of these: {', '.join(sorted(known))}.")


def choose_training_scenes(
    purpose: Purpose,
    *,
    sources: Collection[str] | None = None,
    kinds: Collection[str] | None = None,
    needs: Collection[Need] = (),
    accept_wrong: Collection[Part] = (),
    count: int | None = None,
    seed: int = 0,
) -> list[str]:
    rows = read_training_list()
    refuse_unknown([purpose], SPLITS)
    refuse_unknown(sources or (), {row["source"] for row in rows.values()})
    refuse_unknown(kinds or (), {row["kind"] for row in rows.values()})
    refuse_unknown(needs, get_args(Need))
    refuse_unknown(accept_wrong, get_args(Part))
    needed_parts = set(needs) - {"own splats"}
    complete = [
        name
        for name, row in rows.items()
        if row["split"] == SPLITS[purpose]
        and (sources is None or row["source"] in sources)
        and (kinds is None or row["kind"] in kinds)
        and all(row[f"{part}_fit"] for part in needed_parts)
        and ("cameras" not in needs or row["photos"] != "0")
        and ("own splats" not in needs or name in read_own_splat_names())
    ]
    must_fit = needed_parts - set(accept_wrong)
    right = [
        name
        for name in complete
        if all(rows[name][f"{part}_fit"] != "no" for part in must_fit)
    ]
    shuffled = sorted(
        right, key=lambda name: sha256(f"{seed} {name}".encode()).digest()
    )
    chosen = sorted(shuffled[:count])
    if len(chosen) < (count or 1):
        raise LookupError(
            f"You asked for {count or 'at least one'} of the scenes for {purpose}, "
            f"but only {len(right)} have all of this."
        )
    per_source = Counter(name.split("/")[0] for name in chosen)
    print(
        f"{len(chosen)} of {len(right)} scenes for {purpose}: "
        + ", ".join(f"{number} {source}" for source, number in per_source.items())
        + f". Left out: {len(complete) - len(right)} with a wrong part."
    )
    return chosen


def open_training_scene(
    name: str, purpose: Purpose, *, accept_wrong: Collection[Part] = ()
) -> TrainingScene:
    refuse_unknown([purpose], SPLITS)
    refuse_unknown(accept_wrong, get_args(Part))
    refuse_test_scenes(name)
    row = read_training_list().get(name)
    if row is None:
        raise LookupError(
            f"{name} is not a training scene, because data/scenes.csv does not have it."
        )
    if row["split"] != SPLITS[purpose]:
        raise LockedSceneError(
            f"{name} is in the split {row['split']}, so nobody may use it for "
            f"{purpose}: docs/training-scenes.md says what each split is for."
        )
    folder = Path("/scenes") / name
    facts = json.loads((folder / "scene.json").read_bytes())
    verdicts: dict[Part, str] = {
        part: row[f"{part}_fit"] for part in get_args(Part) if row[f"{part}_fit"]
    }
    parts = {
        part
        for part, verdict in verdicts.items()
        if verdict != "no" or part in accept_wrong
    }
    return TrainingScene(
        name=name,
        folder=folder,
        licence=facts["licence"],
        credit=facts["credit"],
        units=facts["units"],
        up=facts["up"] if "up" in parts else None,
        notes=facts["notes"],
        defects=facts["defects"],
        verdicts=verdicts,
        parts=parts,
        wrong_photos=(facts["camera_check"] or {}).get("wrong_photos", []),
        roles=facts["roles"],
        mask_white=facts["mask_white"],
        splat_count=int(row["splats"]),
        splat_scores=facts.get("splat_scores", {}),
        own_splat_names=read_own_splat_names().get(name, []),
    )
