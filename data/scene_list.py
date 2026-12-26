"""Reads and checks the lists of all training scenes and of our own splats of them,
see docs/training-scenes.md."""

import csv
import sys
from argparse import ArgumentParser
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal, get_args

from shared.locked_scenes import LockedSceneError, refuse_test_scenes

SCENE_LIST = Path("data/scenes.csv")
OWN_SPLATS = Path("data/splats.csv")
COUNTS = ("photos", "masks", "depth_maps", "splats", "points")
PARTS = ("cameras", "depth", "splat", "points", "mask", "up")
COLUMNS = (
    "source",
    "scene",
    "licence",
    "kind",
    "place",
    "split",
    *COUNTS,
    *(f"{part}_fit" for part in PARTS),
    "caption",
    "defects",
    "tier",
    "photo_roles",
)
SPLAT_COLUMNS = (
    "source",
    "scene",
    "splat",
    "made",
    "rule",
    "drawing",
    "steps",
    "splats",
    "photos",
    "fair_photos",
    "dead_splats",
    "psnr",
    "ssim",
    "lpips_alex",
    "lpips_vgg",
)
MOST_SPLATS = 1_000_000
MOST_BAD_SPLATS = 8
MOST_DEAD_SHARE = 0.1
# With less, blobs and smears cover most views.
LEAST_GOOD_PSNR = 17
LICENCES = {
    "blendedmvs": "CC BY 4.0",
    "megalith": "https://creativecommons.org/publicdomain/zero/1.0/",
    "ppisp": "CC BY 4.0",
    "splatpipe": "CC BY 4.0",
    "tartanair": "CC BY 4.0",
    "uco3d": "CC BY 4.0",
    "wanderland": "Apache-2.0",
}
Kind = Literal["object", "room", "building", "street", "nature", "single photo"]
ALLOWED = {
    "kind": get_args(Kind),
    "split": ("train", "val", "locked"),
    **{f"{part}_fit": ("", "yes", "no", "unknown") for part in PARTS},
    "caption": ("yes", "no"),
    "tier": ("", "showcase", "evaluation_ready", "training_ready"),
    "photo_roles": ("", "known", "unknown"),
}
# Names that `refuse_test_scenes` does not know: the rooms of Eyeful Tower that we did not
# copy, and Zip-NeRF. See "Test only" in data/DATASETS.md.
MORE_TEST_SCENES = {
    *("eyeful_room", "meeting_room", "office1a", "office1b", "office1c", "office2"),
    *("office_view1", "playroom", "playroom_med", "raf_emptyroom"),
    *("raf_furnishedroom", "table", "vr_room", "workshop"),
    *("alameda", "berlin", "london", "nyc"),
}
# Over the names of all locked scenes. They never change, so neither does this.
LOCKED_SHA256 = "f845bb9adab31888277a7071dcd95e94edb0ee6db1f81bddf0c7ae21be59ca0f"
CAPTURES_WITHOUT_CAMERAS = (
    "stones",
    "roomy",
    "video-construction",
    "mtfconst",
    "hallway-two",
)
WANDERLAND_TAGS_NOT_LOCKED = {
    "nvs_split_assignment_error",
    "nvs_missing_test_trajectory",
    "pose_scale",
    "bad_mask",
}
WANDERLAND_TAGS_NOT_ABOUT_QUALITY = {
    "nvs_split_assignment_error",
    "nvs_missing_test_trajectory",
    "instruction_placeholder",
    "navmesh_segmentation",
}

type Scene = Mapping[str, str]
type OwnSplat = Mapping[str, str]


def read_table(path: Path, columns: Sequence[str]) -> dict[int, dict[str, str]]:
    """Returns the rows by their line in the file."""
    with path.open(newline="") as table:
        rows = csv.DictReader(table, strict=True)
        if tuple(rows.fieldnames or ()) != tuple(columns):
            sys.exit(f"{path}: the first line has to be {','.join(columns)}")
        found = {}
        for row in rows:
            if None in row or None in row.values():
                sys.exit(
                    f"{path} line {rows.line_num}: "
                    f"this line does not have {len(columns)} columns"
                )
            found[rows.line_num] = row
        return found


def read_scene_list() -> dict[int, dict[str, str]]:
    return read_table(SCENE_LIST, COLUMNS)


def read_own_splats() -> dict[int, dict[str, str]]:
    return read_table(OWN_SPLATS, SPLAT_COLUMNS)


def defects_of(scene: Scene) -> set[str]:
    return set(filter(None, scene["defects"].split("; ")))


def name_of(scene: Scene | OwnSplat) -> str:
    return f"{scene['source']}/{scene['scene']}"


def check_scene(scene: Scene) -> Iterator[str]:
    """Checks what one row can tell on its own."""
    source = scene["source"]
    if source not in LICENCES:
        yield f"the source {source!r} is not allowed, only {', '.join(LICENCES)}"
    elif scene["licence"] != LICENCES[source]:
        yield f"the licence is {scene['licence']!r} instead of {LICENCES[source]!r}"
    if scene["scene"].lower() in MORE_TEST_SCENES:
        yield "this is a test scene, and models never train on test scenes"
    if not scene["scene"]:
        yield "the scene has no name"
    if not scene["place"]:
        yield "the place is missing"
    for column, allowed in ALLOWED.items():
        if scene[column] not in allowed:
            choice = ", ".join(value or "nothing" for value in allowed)
            yield f"{column} is {scene[column]!r}, but only these are allowed: {choice}"
    for column in COUNTS:
        if not (scene[column].isascii() and scene[column].isdecimal()):
            yield f"{column} is {scene[column]!r} instead of a number"
    if scene["cameras_fit"] == "no":
        yield "its cameras do not fit its photos, so no model can learn from it"
    if not scene["cameras_fit"] and scene["kind"] != "single photo":
        yield "its cameras are not checked yet, see data/check_cameras.py"
    if (source, scene["split"], scene["photo_roles"]) == (
        "wanderland",
        "train",
        "unknown",
    ):
        yield "the roles of its photos are unknown, so it cannot be in train"
    if scene["split"] == "locked":
        yield from check_locked_scene(scene)


def check_locked_scene(scene: Scene) -> Iterator[str]:
    match scene["source"]:
        case "wanderland":
            if scene["tier"] not in ("showcase", "evaluation_ready"):
                yield (
                    f"a locked Wanderland scene cannot have the tier {scene['tier']!r}"
                )
            for tag in sorted(defects_of(scene) & WANDERLAND_TAGS_NOT_LOCKED):
                yield f"a locked Wanderland scene cannot have the tag {tag}"
        case "splatpipe":
            if scene["scene"].startswith(CAPTURES_WITHOUT_CAMERAS):
                yield "a locked SplatPipe capture needs cameras, and this one has none"
        case "tartanair":
            if scene["kind"] != "room":
                yield "a locked TartanAir world has to be indoors, so its kind is room"


def check_test_scenes(scenes: Sequence[tuple[int, Scene]]) -> Iterator[str]:
    """Halves the list to find a refused scene. Each question reads all test scenes."""
    try:
        refuse_test_scenes(*(scene["scene"] for _, scene in scenes))
    except LockedSceneError as error:
        if len(scenes) == 1:
            ((line, scene),) = scenes
            yield f"line {line}, {name_of(scene)}: {error}"
            return
        half = len(scenes) // 2
        yield from check_test_scenes(scenes[:half])
        yield from check_test_scenes(scenes[half:])


def check_each_scene_once(scenes: Mapping[int, Scene]) -> Iterator[str]:
    first_lines: dict[str, int] = {}
    for line, scene in scenes.items():
        first_line = first_lines.setdefault(name_of(scene), line)
        if first_line != line:
            yield (
                f"line {line}, {name_of(scene)}: "
                f"this scene is already in line {first_line}"
            )


def check_places(scenes: Mapping[int, Scene]) -> Iterator[str]:
    first_of_place: dict[str, tuple[int, Scene]] = {}
    for line, scene in scenes.items():
        if not scene["place"]:
            continue
        first_line, first = first_of_place.setdefault(scene["place"], (line, scene))
        if scene["split"] != first["split"]:
            yield (
                f"line {line}, {name_of(scene)}: the split is {scene['split']!r}, but "
                f"the place {scene['place']!r} has {first['split']!r} "
                f"in line {first_line}"
            )


def check_locked_names(scenes: Sequence[Scene]) -> Iterator[str]:
    names = sorted(name_of(scene) for scene in scenes if scene["split"] == "locked")
    if sha256("\n".join(names).encode()).hexdigest() != LOCKED_SHA256:
        yield "the locked scenes are not the ones we chose, and they must never change"


def check_numbers(scenes: Sequence[Scene]) -> Iterator[str]:
    """Checks how many scenes each split has, see "Splits" in the docs."""

    def select(source: str, *splits: str) -> list[Scene]:
        return [
            scene
            for scene in scenes
            if scene["source"] == source and scene["split"] in splits
        ]

    def places(selected: Sequence[Scene]) -> int:
        return len({scene["place"] for scene in selected})

    def tagged(selected: Sequence[Scene], tag: str) -> int:
        return sum(tag in defects_of(scene) for scene in selected)

    wanderland = select("wanderland", "locked")
    wanderland_not_train = select("wanderland", "val", "locked")
    splatpipe = select("splatpipe", "locked")
    uco3d = select("uco3d", "locked")
    tartanair = select("tartanair", "locked")
    megalith_val = select("megalith", "val")
    for name, count, wanted in (
        ("locked Wanderland scenes", len(wanderland), 20),
        ("locked SplatPipe captures", len(splatpipe), 4),
        ("locked uCO3D objects", len(uco3d), 100),
        ("kinds of locked uCO3D objects", places(uco3d), 5),
        ("locked BlendedMVS places", places(select("blendedmvs", "locked")), 6),
        ("locked TartanAir worlds", places(tartanair), 2),
        ("locked PPISP scenes", len(select("ppisp", "locked")), 0),
        ("locked Megalith photos", len(select("megalith", "locked")), 100),
        ("Megalith photos in val", len(megalith_val), 100),
    ):
        if count != wanted:
            yield f"there are {count} {name} instead of {wanted}"

    rooms = sum(scene["kind"] == "room" for scene in splatpipe)
    without_quality_tag = sum(
        defects_of(scene) <= WANDERLAND_TAGS_NOT_ABOUT_QUALITY
        for scene in wanderland_not_train
    )
    outside = "Wanderland scenes outside train"
    for name, count, least in (
        (
            "locked Wanderland scenes with the tag floaters",
            tagged(wanderland, "floaters"),
            6,
        ),
        ("locked Wanderland scenes with the tag holes", tagged(wanderland, "holes"), 4),
        (
            f"{outside} with the tag floaters",
            tagged(wanderland_not_train, "floaters"),
            35,
        ),
        (f"{outside} with the tag holes", tagged(wanderland_not_train, "holes"), 20),
        (f"{outside} without a quality tag", without_quality_tag, 35),
        ("rooms among the locked SplatPipe captures", rooms, 3),
    ):
        if count < least:
            yield f"there are only {count} {name}, but at least {least} are needed"

    paths_of_world = defaultdict[str, int](int)
    for scene in tartanair:
        paths_of_world[scene["place"]] += 1
    for world, paths in paths_of_world.items():
        if paths != 2:
            yield f"the locked TartanAir world {world!r} has {paths} paths instead of 2"

    # "About" in the request: 10 % more or less for Wanderland, 8 to 12 % for val.
    train = len(select("wanderland", "train"))
    if not 144 <= train <= 176:
        yield f"there are {train} Wanderland scenes in train instead of about 160"
    others = [
        scene for scene in scenes if scene["source"] not in ("wanderland", "megalith")
    ]
    val = sum(scene["split"] == "val" for scene in others)
    if not 0.08 * len(others) <= val <= 0.12 * len(others):
        yield (
            f"{val} of the {len(others)} scenes that are not from Wanderland or "
            "Megalith are in val instead of about one in ten"
        )


def check_own_splat(splat: OwnSplat, splits: Mapping[str, str]) -> Iterator[str]:
    """Checks what one row can tell. `splits` has the split of every listed scene."""
    if name_of(splat) not in splits:
        yield "its scene is not in the list of scenes"
        return
    if int(splat["splats"]) > MOST_SPLATS:
        yield f"it has {splat['splats']} splats, and {MOST_SPLATS} are the limit"
    if int(splat["dead_splats"]) > MOST_DEAD_SHARE * int(splat["splats"]):
        yield f"its fit fell apart, because {splat['dead_splats']} splats are dead"
    if splat["splat"] == "good" and float(splat["psnr"]) < LEAST_GOOD_PSNR:
        yield f"a good splat needs {LEAST_GOOD_PSNR} dB, and it has {splat['psnr']}"
    if splat["rule"] not in ("all pay", "shown pay"):
        yield f"the rule {splat['rule']!r} is not one that we fit with"
    if splat["drawing"] not in ("classic", "antialiased"):
        yield f"the drawing setting {splat['drawing']!r} is not one that we train with"
    for word in splat["made"].split():
        if splits.get(word, splits[name_of(splat)]) != splits[name_of(splat)]:
            yield f"it shows something of {word}, which is in another split"


def check_own_splats(
    splats: Mapping[int, OwnSplat], splits: Mapping[str, str]
) -> Iterator[str]:
    of_scene = defaultdict[str, list[OwnSplat]](list)
    for line, splat in splats.items():
        of_scene[name_of(splat)].append(splat)
        for problem in check_own_splat(splat, splits):
            yield f"line {line}, {name_of(splat)} {splat['splat']}: {problem}"
    for name, own in of_scene.items():
        kinds = [splat["splat"] for splat in own]
        if kinds[0] != "good":
            yield f"{name}: the first splat has to be the good one"
        if len(set(kinds)) < len(kinds):
            yield f"{name}: a splat is there twice"
        if len(kinds) > 1 + MOST_BAD_SPLATS:
            yield f"{name}: there are more than {MOST_BAD_SPLATS} bad splats"
        if len({(splat["drawing"], splat["fair_photos"]) for splat in own}) > 1:
            yield f"{name}: its splats have different drawing settings or fair photos"


def stop_if_any(problems: Sequence[str], path: Path = SCENE_LIST) -> None:
    if problems:
        sys.exit("\n".join(f"{path}: {problem}" for problem in problems))


def main() -> None:
    ArgumentParser(description=__doc__).parse_args()
    scenes = read_scene_list()
    problems = [
        f"line {line}, {name_of(scene)}: {problem}"
        for line, scene in scenes.items()
        for problem in check_scene(scene)
    ]
    problems += check_test_scenes(list(scenes.items()))
    problems += check_each_scene_once(scenes)
    problems += check_places(scenes)
    problems += check_locked_names(list(scenes.values()))
    problems += check_numbers(list(scenes.values()))
    stop_if_any(problems)
    print(f"{SCENE_LIST}: {len(scenes)} scenes, no problem found")

    splats = read_own_splats()
    splits = {name_of(scene): scene["split"] for scene in scenes.values()}
    stop_if_any(list(check_own_splats(splats, splits)), OWN_SPLATS)
    print(f"{OWN_SPLATS}: {len(splats)} splats, no problem found")
