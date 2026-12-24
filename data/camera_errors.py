from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from data.scene import (
    read_cameras,
    read_clouds,
    read_depth,
    read_mask,
    read_object_splats,
    read_photo,
    read_scene,
    read_some_rows,
)
from shared.cameras import Camera

LIMIT_PX = 10.0
MIN_PAIRS = 4
MIN_MATCHES = 15

FLIPPED = "y and z turned over"
INVERTED = "camera-to-world read as world-to-camera"
TURNED_FORWARDS = "world with another up axis, turned forwards"
TURNED_BACKWARDS = "world with another up axis, turned backwards"
QUARTER_TURN = np.array(
    [[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]]
)
# Each mistake has its opposite in this table: the first two undo themselves. So a scene
# that really has one of them fits better after the opposite was applied to it.
WRONG_POSES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    FLIPPED: lambda pose: np.diag([1.0, -1.0, -1.0, 1.0]) @ pose,
    INVERTED: np.linalg.inv,
    TURNED_FORWARDS: lambda pose: pose @ QUARTER_TURN,
    TURNED_BACKWARDS: lambda pose: pose @ QUARTER_TURN.T,
}


@dataclass(frozen=True)
class PhotoPair:
    first: Camera
    second: Camera
    first_px: np.ndarray
    second_px: np.ndarray


def get_intrinsics(camera: Camera) -> np.ndarray:
    across, down = camera.focal
    x, y = camera.centre
    return np.array([[across, 0, x], [0, down, y], [0, 0, 1]])


def project(world: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    rotation, translation = np.split(camera.world_to_camera[:3], [3], axis=1)
    image = (world @ rotation.T + translation.T) @ get_intrinsics(camera).T
    depth = image[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return image[:, :2] / depth[:, None], depth


def lift(pixels: np.ndarray, depth: np.ndarray, camera: Camera) -> np.ndarray:
    rays = np.column_stack([pixels, np.ones(len(pixels))])
    seen = (rays @ np.linalg.inv(get_intrinsics(camera)).T) * depth[:, None]
    camera_to_world = np.linalg.inv(camera.world_to_camera)
    return seen @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def is_in_frame(pixels: np.ndarray, depth: np.ndarray, camera: Camera) -> np.ndarray:
    size = [camera.width, camera.height]
    return (depth > 0) & np.all((pixels >= 0) & (pixels < size), axis=1)


def find_partners(cameras: list[Camera], index: int, similar: int = 2) -> list[int]:
    poses = np.stack([np.linalg.inv(camera.world_to_camera) for camera in cameras])
    directions, centres = poses[:, :3, 2], poses[:, :3, 3]
    cosines = np.clip(directions @ directions[index], -1, 1)
    angles = np.degrees(np.arccos(cosines))
    distances = np.linalg.norm(centres - centres[index], axis=1)

    similar_views = [
        other
        for other in np.argsort(distances)
        if other != index and angles[other] < 40
    ][:10]
    similar_views.sort(key=lambda other: abs(angles[other] - 12))
    next_photo = index + 1 if index + 1 < len(cameras) else index - 1
    return list(dict.fromkeys([*map(int, similar_views[:similar]), next_photo]))


class PhotoMatcher:
    def __init__(
        self, folder: Path, hides_people: bool, max_features: int, min_contrast: float
    ) -> None:
        self.folder = folder
        self.hides_people = hides_people
        self.sift = cv2.SIFT.create(max_features, contrastThreshold=min_contrast)
        self.features: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get_features(self, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
        if camera.name not in self.features:
            photo = read_photo(self.folder, camera, cv2.IMREAD_GRAYSCALE)
            usable = read_mask(self.folder, camera.name) if self.hides_people else None
            keypoints, descriptors = self.sift.detectAndCompute(photo, usable)
            pixels = np.array([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
            if descriptors is None:
                descriptors = np.empty((0, 128), np.float32)
            self.features[camera.name] = (pixels + 0.5, descriptors)
        return self.features[camera.name]

    def match(self, first: Camera, second: Camera) -> PhotoPair | None:
        first_px, first_descriptors = self.get_features(first)
        second_px, second_descriptors = self.get_features(second)
        if min(len(first_px), len(second_px)) < 2:
            return None
        nearest = cv2.BFMatcher().knnMatch(first_descriptors, second_descriptors, k=2)
        matches = np.array(
            [
                (best.queryIdx, best.trainIdx)
                for best, runner_up in nearest
                if best.distance < 0.75 * runner_up.distance
            ]
        ).reshape(-1, 2)
        _, match_of_point, uses = np.unique(
            matches[:, 1], return_index=True, return_counts=True
        )
        matches = matches[match_of_point[uses == 1]]
        if len(matches) < 30:
            return None
        first_px, second_px = first_px[matches[:, 0]], second_px[matches[:, 1]]
        try:
            _, agrees = cv2.findFundamentalMat(
                first_px, second_px, cv2.USAC_MAGSAC, 1.0, 0.999, 2000
            )
        except cv2.error:  # it found no camera motion that fits any of the matches
            return None
        if agrees is None or agrees.sum() < max(30, len(matches) / 2):
            return None
        agrees = agrees.ravel() > 0
        return PhotoPair(first, second, first_px[agrees], second_px[agrees])


def find_pair(
    cameras: list[Camera], index: int, matcher: PhotoMatcher
) -> PhotoPair | None:
    for partner in find_partners(cameras, index):
        if pair := matcher.match(cameras[index], cameras[partner]):
            return pair
    return None


def match_photos(
    cameras: list[Camera],
    indexes: Iterable[int],
    matcher: PhotoMatcher,
    enough_pairs: int,
) -> tuple[list[PhotoPair], list[str]]:
    """The names are of the photos that match no other photo."""
    pairs, unmatched = [], set()
    for index in indexes:
        if pair := find_pair(cameras, index, matcher):
            pairs.append(pair)
        else:
            unmatched.add(cameras[index].name)
        if len(pairs) == enough_pairs:
            break
    return pairs, sorted(unmatched - get_names(pairs))


def get_names(pairs: Iterable[PhotoPair]) -> set[str]:
    return {camera.name for pair in pairs for camera in (pair.first, pair.second)}


def get_view_errors(pair: PhotoPair) -> np.ndarray:
    """Distance from what the second photo shows to the line on which the first
    photo and the two cameras allow it to be, for depths from 0 to infinity."""
    pose = pair.second.world_to_camera @ np.linalg.inv(pair.first.world_to_camera)
    rays = np.column_stack([pair.first_px, np.ones(len(pair.first_px))])
    rays = rays @ np.linalg.inv(get_intrinsics(pair.first)).T
    at_infinity = rays @ (get_intrinsics(pair.second) @ pose[:3, :3]).T
    at_zero = np.broadcast_to(
        get_intrinsics(pair.second) @ pose[:3, 3], at_infinity.shape
    )
    seen = np.column_stack([pair.second_px, np.ones(len(pair.second_px))])

    with np.errstate(divide="ignore", invalid="ignore"):
        line = np.cross(at_infinity, at_zero)
        normal = np.linalg.norm(line[:, :2], axis=1)
        to_line = np.abs(np.sum(line * seen, axis=1)) / normal
        foot = seen[:, :2] - (
            (np.sum(line * seen, axis=1) / normal**2)[:, None] * line[:, :2]
        )
        foot = np.column_stack([foot, np.ones(len(foot))])
        away_from_infinity = np.cross(at_infinity, foot)
        away_from_zero = np.cross(at_zero, foot)
        inverse_depth = -np.sum(away_from_infinity * away_from_zero, axis=1) / np.sum(
            away_from_zero**2, axis=1
        )
        is_foot_visible = (inverse_depth >= 0) & (
            at_infinity[:, 2] + inverse_depth * at_zero[:, 2] > 0
        )
        to_ends = [
            np.where(
                end[:, 2] > 0,
                np.linalg.norm(end[:, :2] / end[:, 2:] - pair.second_px, axis=1),
                np.inf,
            )
            for end in (at_infinity, at_zero)
        ]
    return np.where(is_foot_visible, to_line, np.minimum(*to_ends))


def get_transfer_errors(pair: PhotoPair, depth_map: np.ndarray) -> np.ndarray:
    """Distance from what the second photo shows to where the 3D puts it. It is not a
    number where the 3D has nothing."""
    height, width = depth_map.shape
    scale = [width / pair.first.width, height / pair.first.height]
    columns, rows = (pair.first_px * scale).astype(int).T
    depth = depth_map[rows, columns]
    pixels, second_depth = project(lift(pair.first_px, depth, pair.first), pair.second)
    distances = np.linalg.norm(pixels - pair.second_px, axis=1)
    errors = np.where(second_depth > 0, distances, np.inf)
    return np.where(depth > 0, errors, np.nan)


def draw_depth_map(cloud: np.ndarray, camera: Camera, cell_px: int) -> np.ndarray:
    pixels, depth = project(cloud, camera)
    in_frame = is_in_frame(pixels, depth, camera)
    columns, rows = (pixels[in_frame] / cell_px).astype(int).T
    depth = depth[in_frame]
    far_to_near = np.argsort(-depth)
    depth_map = np.zeros(
        (-(-camera.height // cell_px), -(-camera.width // cell_px)), np.float32
    )
    depth_map[rows[far_to_near], columns[far_to_near]] = depth[far_to_near]
    return depth_map


def turn_wrong(pair: PhotoPair, wrong: str) -> PhotoPair:
    first, second = (
        replace(camera, world_to_camera=WRONG_POSES[wrong](camera.world_to_camera))
        for camera in (pair.first, pair.second)
    )
    return replace(pair, first=first, second=second)


def find_pairs_showing(
    cloud: np.ndarray, cameras: list[Camera], matcher: PhotoMatcher
) -> list[PhotoPair]:
    """A cropped splat is in few photos, so these come from the photos that it fills."""
    few = cloud[:: max(1, len(cloud) // 5000)]
    filled = np.array(
        [np.mean(draw_depth_map(few, camera, cell_px=64) > 0) for camera in cameras]
    )
    if not filled.any():
        return []
    showing = np.flatnonzero(filled >= filled.max() / 2)
    evenly_spread = showing[np.unique(np.linspace(0, len(showing) - 1, 12).astype(int))]
    pairs = (find_pair(cameras, index, matcher) for index in evenly_spread)
    return [pair for pair in pairs if pair]


def is_clearly_worse(error: float, than: float) -> bool:
    return error > max(1.5 * than, than + 2)


def judge_part(
    pairs: Sequence[PhotoPair],
    get_errors: Callable[[PhotoPair], np.ndarray],
    mistakes: Iterable[str],
) -> dict:
    """The errors with a mistake count at the same points as the errors without it. A
    point where the mistake leaves nothing to compare is as wrong as it can be."""

    def get_median_px(errors_of_pairs: Iterable[np.ndarray]) -> float:
        photo_px = max(pairs[0].first.width, pairs[0].first.height)
        medians = [np.median(np.where(np.isnan(e), np.inf, e)) for e in errors_of_pairs]
        return round(float(min(np.median(medians), photo_px)), 2)

    def find_seen(wrong: str | None) -> list[tuple[PhotoPair, np.ndarray, np.ndarray]]:
        errors = [get_errors(turn_wrong(p, wrong) if wrong else p) for p in pairs]
        return [
            (pair, found, is_known)
            for pair, found in zip(pairs, errors, strict=True)
            if (is_known := ~np.isnan(found)).sum() >= MIN_MATCHES
        ]

    seen = find_seen(None)
    if len(seen) < MIN_PAIRS:
        for wrong in mistakes:
            turned = find_seen(wrong)
            if len(turned) < MIN_PAIRS:
                continue
            wrong_px = get_median_px(found[is_known] for _, found, is_known in turned)
            if wrong_px <= LIMIT_PX:
                reason = f"it fits only with this mistake: {wrong}"
                measured = {"with_mistakes_px": {wrong: wrong_px}}
                return {"fits": "no", "reason": reason, **measured}
        reason = f"only {len(seen)} pairs of photos show it, {MIN_PAIRS} are needed"
        return {"fits": "unknown", "reason": reason}

    error_px = get_median_px(found[is_known] for _, found, is_known in seen)
    with_mistakes_px = {
        wrong: get_median_px(
            get_errors(turn_wrong(pair, wrong))[is_known] for pair, _, is_known in seen
        )
        for wrong in mistakes
    }
    measured = {"error_px": error_px, "with_mistakes_px": with_mistakes_px}
    if error_px > LIMIT_PX:
        reason = f"the error is over {LIMIT_PX:g} px"
        return {"fits": "no", "reason": reason, **measured}
    for wrong, wrong_px in with_mistakes_px.items():
        if is_clearly_worse(error_px, than=wrong_px):
            reason = f"it fits better with this mistake: {wrong}"
            return {"fits": "no", "reason": reason, **measured}
    for wrong, wrong_px in with_mistakes_px.items():
        if not is_clearly_worse(wrong_px, than=error_px):
            reason = f"it fits as well with this mistake: {wrong}"
            return {"fits": "unknown", "reason": reason, **measured}
    return {"fits": "yes", **measured}


def get_view_error(pair: PhotoPair) -> float:
    return float(np.median(get_view_errors(pair)))


def find_doubtful_photos(
    folder: Path, cameras: list[Camera], pairs: list[PhotoPair], matcher: PhotoMatcher
) -> dict[str, list[str]]:
    """A pair that is far worse than the others has a wrong camera, a wrong depth map or
    wrong matches, so both of its photos are compared with more photos. A wrong camera
    agrees with none of them. A double exposed photo or a facade that repeats agrees
    with some. Glass has the depth of what is behind it, but its camera is right."""
    if not pairs:
        return {"wrong_photos": [], "unclear_photos": []}

    def fits_depth(pair: PhotoPair) -> bool:
        depth_map = read_depth(folder, pair.first.name)
        if depth_map is None:
            return True
        errors = get_transfer_errors(pair, depth_map)
        errors = errors[~np.isnan(errors)]
        return len(errors) < MIN_MATCHES or bool(np.median(errors) <= LIMIT_PX)

    usual_px = np.median([get_view_error(pair) for pair in pairs])
    limit_px = np.clip(5 * usual_px, 3, LIMIT_PX)
    suspects = {
        camera.name
        for pair in pairs
        if get_view_error(pair) > limit_px or not fits_depth(pair)
        for camera in (pair.first, pair.second)
    }
    most_are_doubtful = len(suspects) > len(pairs)
    if usual_px > LIMIT_PX or most_are_doubtful:
        return {"wrong_photos": [], "unclear_photos": []}

    wrong, agreeing = [], {}
    for index, camera in enumerate(cameras):
        if camera.name not in suspects:
            continue
        partners = find_partners(cameras, index, similar=8)
        found = [matcher.match(camera, cameras[partner]) for partner in partners]
        compared = [pair for pair in found if pair]
        views = {p.second.name: get_view_error(p) <= limit_px for p in compared}
        agrees = {
            p.second.name: views[p.second.name] and fits_depth(p) for p in compared
        }
        if (
            len(agrees) >= MIN_PAIRS
            and not any(agrees.values())
            and not all(views.values())
        ):
            wrong.append(camera.name)
        agreeing[camera.name] = agrees
    unclear = []
    for name, agrees in agreeing.items():
        others = [fits for other, fits in agrees.items() if other not in wrong]
        if name not in wrong and (sum(others) < 2 or np.mean(others) <= 0.5):
            unclear.append(name)
    return {"wrong_photos": wrong, "unclear_photos": unclear}


def judge_mask(
    folder: Path, splats: np.ndarray, cameras: Iterable[Camera], splat_fits: str
) -> dict:
    """When the object of the splat lies on a small mask, both are right. When it does
    not, the mask is only wrong if the splat is known to fit."""
    shares, white_shares = [], []
    for camera in cameras:
        mask = read_mask(folder, camera.name)
        if mask is None or not mask.any():
            continue
        pixels, depth = project(splats, camera)
        in_frame = is_in_frame(pixels, depth, camera)
        columns, rows = pixels[in_frame].astype(int).T
        shares.append(np.mean(mask[rows, columns] > 127) if in_frame.any() else 0.0)
        white_shares.append(np.mean(mask > 127))
    if len(shares) < MIN_PAIRS:
        reason = f"only {len(shares)} of the compared photos have a mask"
        return {"fits": "unknown", "reason": reason}
    share, white_share = np.median(shares), np.median(white_shares)
    measured = {
        "splats_on_mask": round(float(share), 3),
        "white_share": round(float(white_share), 3),
    }
    if share < 0.8 and splat_fits == "yes":
        reason = "under 80 % of the splats of the object are on it"
        return {"fits": "no", "reason": reason, **measured}
    if share < 0.8:
        reason = "the splat is not on it, but is not known to fit itself"
        return {"fits": "unknown", "reason": reason, **measured}
    if white_share > 0.7:
        reason = "it fills the photos, so everything is on it"
        return {"fits": "unknown", "reason": reason, **measured}
    return {"fits": "yes", **measured}


def judge_object(
    folder: Path, pairs: Iterable[PhotoPair], splat: dict
) -> dict[str, dict]:
    if "object" not in read_some_rows(folder / "splat.ply", max_rows=1).names:
        reason = "the splat does not say which part of it is the object"
        return {"mask": {"fits": "unknown", "reason": reason}}
    cameras = [pair.first for pair in pairs]
    mask = judge_mask(folder, read_object_splats(folder), cameras, splat["fits"])
    if splat["fits"] == "unknown" and mask["fits"] == "yes":
        reason = "few pairs of photos show it, but its object lies on the masks"
        splat = {**splat, "fits": "yes", "reason": reason}
    return {"splat": splat, "mask": mask}


def judge_up(stored: Sequence[float], photos_up: np.ndarray) -> dict:
    """A video that looks down on its object from one side is honestly off by some
    angle. A wrong axis is off by about 90 degrees, and upside down by 180."""
    level = np.linalg.norm(photos_up)
    if level < 0.8:
        reason = "the camera was not held level enough to tell"
        return {"fits": "unknown", "reason": reason}
    cosine = np.dot(stored, photos_up) / level / np.linalg.norm(stored)
    angle = round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 1)
    if angle > 75:
        reason = "the photos say another direction"
        return {"fits": "no", "reason": reason, "angle_degrees": angle}
    if angle > 45:
        reason = "the camera looked steeply up or down, or it is wrong"
        return {"fits": "unknown", "reason": reason, "angle_degrees": angle}
    return {"fits": "yes", "angle_degrees": angle}


@dataclass(frozen=True)
class ComparedPhotos:
    all_pairs: list[PhotoPair]
    named: dict[str, list[str]]
    matcher: PhotoMatcher

    def without_doubtful(self, pairs: Iterable[PhotoPair]) -> list[PhotoPair]:
        doubtful = {*self.named["wrong_photos"], *self.named["unclear_photos"]}
        return [pair for pair in pairs if doubtful.isdisjoint(get_names([pair]))]

    def judge_cameras(self) -> dict:
        pairs = self.without_doubtful(self.all_pairs)
        return judge_part(pairs, get_view_errors, (FLIPPED, INVERTED))


def compare_photos(folder: Path, scene: dict, cameras: list[Camera]) -> ComparedPhotos:
    """Ten photos are enough when the cameras fit them. If not, up to 40 others are
    compared as well, and weak features count too. Before cameras are called wrong,
    twice as many pairs have a say."""
    hides_people = scene.get("mask_white") == "keep"
    evenly_spread = np.unique(np.linspace(0, len(cameras) - 1, 10).astype(int))
    others = np.setdiff1d(np.arange(len(cameras)), evenly_spread)
    more = np.random.default_rng(0).permutation(others)[:40]

    def compare(
        indexes: Iterable[int], matcher: PhotoMatcher, enough_pairs: int
    ) -> ComparedPhotos:
        pairs, unmatched = match_photos(cameras, indexes, matcher, enough_pairs)
        doubtful = find_doubtful_photos(folder, cameras, pairs, matcher)
        named = {**doubtful, "unmatched_photos": unmatched}
        return ComparedPhotos(pairs, named, matcher)

    usual = PhotoMatcher(folder, hides_people, 2000, 0.04)
    compared = compare(evenly_spread, usual, enough_pairs=10)
    fits = compared.judge_cameras()["fits"]
    if fits == "yes":
        return compared
    strong = PhotoMatcher(folder, hides_people, 4000, 0.02)
    enough_pairs = 20 if fits == "no" else 10
    return compare([*evenly_spread, *more], strong, enough_pairs)


def judge_photos(folder: Path, scene: dict, cameras: list[Camera]) -> dict:
    compared = compare_photos(folder, scene, cameras)
    pairs = compared.without_doubtful(compared.all_pairs)
    parts = {"cameras": compared.judge_cameras()}
    if (folder / "depth").exists():
        depth_maps = {
            pair.first.name: read_depth(folder, pair.first.name) for pair in pairs
        }

        def get_depth_errors(pair: PhotoPair) -> np.ndarray:
            depth_map = depth_maps[pair.first.name]
            return get_transfer_errors(
                pair, np.zeros((1, 1)) if depth_map is None else depth_map
            )

        parts["depth"] = judge_part(pairs, get_depth_errors, (FLIPPED, INVERTED))
    for part, cloud in read_clouds(folder).items():

        def get_cloud_errors(pair: PhotoPair, cloud: np.ndarray = cloud) -> np.ndarray:
            return get_transfer_errors(pair, draw_depth_map(cloud, pair.first, 8))

        parts[part] = judge_part(pairs, get_cloud_errors, WRONG_POSES)
        if "error_px" not in parts[part]:
            more = find_pairs_showing(cloud, cameras, compared.matcher)
            parts[part] = judge_part(
                [*pairs, *compared.without_doubtful(more)],
                get_cloud_errors,
                WRONG_POSES,
            )
    if scene.get("mask_white") == "object" and "splat" in parts:
        parts |= judge_object(folder, pairs, parts["splat"])
    photo_px = max(cameras[0].width, cameras[0].height)
    worst_px = max(map(get_view_error, compared.all_pairs), default=None)
    return {
        "parts": parts,
        "pairs": len(compared.all_pairs),
        "matches": sum(len(pair.first_px) for pair in compared.all_pairs),
        "worst_pair_px": worst_px and round(min(worst_px, photo_px), 2),
        **compared.named,
    }


def check_scene(folder: Path) -> dict:
    """What docs/training-scenes.md calls `camera_check`."""
    scene = read_scene(folder)
    models = [name for name in ("sparse/0", "sparse/all") if (folder / name).exists()]
    if not models:
        return {"parts": {}}
    cameras = read_cameras(folder, models[0])
    if models[0] == "sparse/0":
        camera_check = judge_photos(folder, scene, cameras)
    else:
        no_photos = {"fits": "unknown", "reason": "the scene has no photos"}
        files = {"depth": "depth", "splat": "splat.ply", "points": "points.ply"}
        stored = [part for part, file in files.items() if (folder / file).exists()]
        camera_check = {"parts": dict.fromkeys(["cameras", *stored], no_photos)}

    photos_up = -np.mean([camera.world_to_camera[1, :3] for camera in cameras], axis=0)
    level = np.linalg.norm(photos_up)
    if scene["up"]:
        camera_check["parts"]["up"] = judge_up(scene["up"], photos_up)
    direction = (photos_up / level).round(3).tolist()
    return {
        **camera_check,
        "photos_up": {"direction": direction, "level": round(float(level), 3)},
    }
