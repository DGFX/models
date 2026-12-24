"""Finds scenes of one source that show the same place, by matching their photos."""

import csv
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import SCENES, image, volume
from data.scene import encode

WORDS = 64
MATCHING_THREADS = 8

app = modal.App(
    "dgfx-models-same-place",
    image=image,
    volumes={str(SCENES): volume.read_only()},
)


@dataclass(frozen=True)
class Photo:
    """`corners` are in pixels, `features` holds one SIFT feature for each of them."""

    path: Path
    corners: NDArray[np.float32]
    features: NDArray[np.uint8]


@dataclass(frozen=True)
class PhotoMatch:
    """`corners` are the numbers of the matching corners, one row per match."""

    first: Photo
    second: Photo
    corners: NDArray[np.intp]

    @property
    def points(self) -> int:
        return len(self.corners)


@dataclass(frozen=True)
class ScenePair:
    """`points` match in the best pair of photos, which is the picture.

    `photos` of the first scene have at least 25 matching points in the second one.
    """

    first: str
    second: str
    points: int
    photos: int
    picture: bytes

    @property
    def proof(self) -> str:
        """Photos of different places had up to 15 matching points in BlendedMVS."""
        if self.photos >= 3:
            return "strong"
        return "weak" if self.points > 15 else "none"


def read_pixels(path: Path, flags: int) -> NDArray:
    pixels = cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise ValueError(f"{path} is not a picture")
    return pixels


def read_photo(path: Path) -> Photo | None:
    corners, features = cv2.SIFT.create(nfeatures=600).detectAndCompute(
        read_pixels(path, cv2.IMREAD_GRAYSCALE), None
    )
    if len(corners) < 20:
        return None
    return Photo(
        path,
        np.array(cv2.KeyPoint.convert(corners), np.float32),
        features.astype(np.uint8),
    )


@app.function(cpu=1, memory=1024, max_containers=20, timeout=600, scaledown_window=2)
def read_scene(source: str, scene: str, photos_per_scene: int) -> list[Photo]:
    """Reads photos that are spread evenly over the scene."""
    cv2.setNumThreads(1)
    paths = sorted((SCENES / source / scene / "images").glob("*.jpg"))
    count = min(photos_per_scene, len(paths))
    chosen = [paths[i * len(paths) // count] for i in range(count)]
    with ThreadPoolExecutor(8) as threads:
        return [photo for photo in threads.map(read_photo, chosen) if photo]


def unit_features(photo: Photo) -> NDArray[np.float32]:
    """Square roots, because they tell SIFT features apart better (RootSIFT)."""
    features = photo.features.astype(np.float32)
    return np.sqrt(features / features.sum(1, keepdims=True))


def choose_words(photos: Sequence[Photo]) -> NDArray[np.float32]:
    chosen = photos[:: len(photos) // 300 + 1]
    features = np.concatenate([unit_features(photo)[::3] for photo in chosen])
    cv2.setRNGSeed(0)
    stop = (cv2.TERM_CRITERIA_MAX_ITER, 15, 0)
    _, _, words = cv2.kmeans(features, WORDS, None, stop, 1, cv2.KMEANS_PP_CENTERS)
    return words.astype(np.float32)


def summarise(photo: Photo, words: NDArray[np.float32]) -> NDArray[np.float32]:
    """Returns one vector. Photos that look alike have similar ones (VLAD)."""
    features = unit_features(photo)
    nearest = np.argmax(features @ words.T - (words**2).sum(1) / 2, axis=1)
    has_word = np.eye(WORDS, dtype=np.float32)[nearest]
    offsets = has_word.T @ features - has_word.sum(0)[:, None] * words
    offsets /= np.linalg.norm(offsets, axis=1, keepdims=True) + 1e-6
    return (offsets / np.linalg.norm(offsets)).ravel()


def match_photos(first: Photo, second: Photo) -> PhotoMatch:
    similarity = unit_features(first) @ unit_features(second).T
    rows = np.arange(len(similarity))
    nearest = similarity.argmax(1)
    best = similarity[rows, nearest]
    is_mutual = similarity.argmax(0)[nearest] == rows
    # The nearest feature has to be clearly nearer than the next one. The square of
    # the distance between two unit vectors is 2 - 2 * similarity.
    similarity[rows, nearest] = -1
    is_clear = 1 - best < 0.8**2 * (1 - similarity.max(1))
    chosen = np.flatnonzero(is_mutual & is_clear)
    corners = np.stack([chosen, nearest[chosen]], axis=1)

    fits = None
    if len(corners) >= 12:
        # Keeps the matches that one movement of the camera can explain.
        _, fits = cv2.findFundamentalMat(
            first.corners[corners[:, 0]],
            second.corners[corners[:, 1]],
            cv2.FM_RANSAC,
            1.5,
            0.999,
            2000,
        )
    if fits is None:
        return PhotoMatch(first, second, corners[:0])
    return PhotoMatch(first, second, corners[fits.ravel() == 1])


def draw_match(match: PhotoMatch) -> bytes:
    def corners(photo: Photo) -> list[cv2.KeyPoint]:
        return [cv2.KeyPoint(float(x), float(y), 1) for x, y in photo.corners]

    picture = cv2.drawMatches(
        read_pixels(match.first.path, cv2.IMREAD_COLOR),
        corners(match.first),
        read_pixels(match.second.path, cv2.IMREAD_COLOR),
        corners(match.second),
        [cv2.DMatch(int(first), int(second), 0) for first, second in match.corners],
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS,
    )
    height, width = picture.shape[:2]
    size = 1200, round(height * 1200 / width)
    return encode(".jpg", cv2.resize(picture, size, interpolation=cv2.INTER_AREA))


@app.function(
    cpu=MATCHING_THREADS,
    memory=4096,
    max_containers=1,
    timeout=1200,
    scaledown_window=2,
    # The photos are already spread over the threads, so NumPy must not add its own.
    env={"OPENBLAS_NUM_THREADS": "1"},
)
def find_pairs(source: str, photos_per_scene: int, shown: int) -> list[ScenePair]:
    cv2.setNumThreads(1)
    started = time.monotonic()
    scenes = sorted(path.parent.name for path in (SCENES / source).glob("*/scene.json"))
    photos = dict(
        zip(
            scenes,
            read_scene.starmap((source, scene, photos_per_scene) for scene in scenes),
            strict=True,
        )
    )
    read = time.monotonic()
    words = choose_words([photo for scene in scenes for photo in photos[scene]])
    summaries = {
        scene: np.stack([summarise(photo, words) for photo in photos[scene]])
        for scene in scenes
        if photos[scene]
    }

    def match_scenes(pair: tuple[str, str], photo_pairs: int) -> list[PhotoMatch]:
        """Matches the pairs of photos that look most alike, best match first."""
        first, second = pair
        likeness = summaries[first] @ summaries[second].T
        most_alike = np.argsort(-likeness.max(1))[:photo_pairs]
        matches = [
            match_photos(photos[first][i], photos[second][likeness[i].argmax()])
            for i in most_alike
        ]
        return sorted(matches, key=lambda match: match.points, reverse=True)

    def look_closer(pair: tuple[str, str]) -> ScenePair:
        matches = match_scenes(pair, photos_per_scene)
        return ScenePair(
            *pair,
            points=matches[0].points,
            photos=sum(match.points >= 25 for match in matches),
            picture=draw_match(matches[0]),
        )

    pairs = list(combinations(summaries, 2))
    with ThreadPoolExecutor(MATCHING_THREADS) as threads:
        points = list(threads.map(lambda pair: match_scenes(pair, 4)[0].points, pairs))
        best = sorted(zip(points, pairs, strict=True), reverse=True)[:shown]
        found = list(threads.map(look_closer, [pair for _, pair in best]))

    matched = time.monotonic()
    print(
        f"{len(scenes)} scenes, {sum(map(len, photos.values()))} photos: "
        f"{read - started:.0f} s for reading, "
        f"{matched - read:.0f} s for {len(pairs)} pairs of scenes"
    )
    return sorted(found, key=lambda pair: (pair.photos, pair.points), reverse=True)


@app.local_entrypoint()
def main(source: str, output: str, photos_per_scene: int = 40, shown: int = 40) -> None:
    """Writes the pairs with the best proof and a picture of each one to `output`."""
    pairs = find_pairs.remote(source, photos_per_scene, shown)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "pairs.csv").open("w", newline="") as table:
        rows = csv.writer(table)
        rows.writerow(["proof", "points", "photos", "first", "second", "picture"])
        for number, pair in enumerate(pairs, start=1):
            picture = f"{number:03d}.jpg"
            (folder / picture).write_bytes(pair.picture)
            rows.writerow(
                [pair.proof, pair.points, pair.photos, pair.first, pair.second, picture]
            )
            print(
                f"{picture} proof: {pair.proof}, {pair.points} matching points, "
                f"{pair.photos} photos, {pair.first} and {pair.second}"
            )
