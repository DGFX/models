from dataclasses import replace
from itertools import batched
from pathlib import Path

import cv2
import modal
import numpy as np

from data.camera_errors import (
    draw_depth_map,
    find_partners,
    is_in_frame,
    lift,
    project,
)
from data.scene_files import (
    SCENES,
    Camera,
    get_scenes,
    image,
    positions_from_rows,
    read_cameras,
    read_clouds,
    read_depth,
    read_image,
    read_mask,
    read_opaque_splats,
    read_photo,
    read_scene,
    scenes_volume,
)

app = modal.App("dgfx-models-draw-scenes", image=image)


def write_text(width: int, text: str) -> np.ndarray:
    strip = np.full((18, width, 3), 255, np.uint8)
    cv2.putText(strip, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return strip


def stack_rows(tiles: list[np.ndarray], columns: int) -> np.ndarray:
    height = max(tile.shape[0] for tile in tiles)
    width = max(tile.shape[1] for tile in tiles)
    padded = [
        cv2.copyMakeBorder(
            tile,
            0,
            height - tile.shape[0] + 6,
            0,
            width - tile.shape[1] + 6,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
        for tile in tiles
    ]
    padded += [np.full_like(padded[0], 255)] * (-len(padded) % columns)
    return np.vstack([np.hstack(row) for row in batched(padded, columns)])


def read_depth_cloud(folder: Path, cameras: list[Camera], index: int) -> np.ndarray:
    """The depth maps of the photos next to this one, but not its own."""
    lifted = [np.empty((0, 3))]
    for partner in find_partners(cameras, index):
        camera = cameras[partner]
        depth_map = read_depth(folder, camera.photo)
        if depth_map is None:
            continue
        rows, columns = np.nonzero(depth_map[::4, ::4])
        depth = depth_map[::4, ::4][rows, columns]
        scale = [camera.width / depth_map.shape[1], camera.height / depth_map.shape[0]]
        pixels = (np.column_stack([columns, rows]) * 4 + 0.5) * scale
        lifted.append(lift(pixels, depth, camera))
    return np.concatenate(lifted)


def draw_dots(photo: np.ndarray, cloud: np.ndarray, camera: Camera) -> np.ndarray:
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    picture = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR) // 2 + 60
    pixels, depth = project(cloud, camera)
    in_frame = is_in_frame(pixels, depth, camera)
    if not in_frame.any():
        return picture
    pixels, depth = pixels[in_frame], depth[in_frame]
    columns, rows = (pixels / 5).astype(int).T
    front = draw_depth_map(cloud[in_frame], camera, cell_px=5)[rows, columns]
    is_front = depth <= front * 1.0001
    pixels, depth = pixels[is_front].astype(int), depth[is_front]

    nearness = 1 - np.argsort(np.argsort(depth)) / len(depth)
    colours = cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    for (x, y), colour in zip(pixels, colours.reshape(-1, 3), strict=True):
        picture[max(y - 1, 0) : y + 1, max(x - 1, 0) : x + 1] = colour
    return picture


def draw_photo_with_clouds(
    folder: Path, photo_name: str | None, share: float
) -> np.ndarray:
    scene = read_scene(folder)
    cameras = read_cameras(folder)
    names = [camera.photo for camera in cameras]
    index = names.index(photo_name) if photo_name else int(share * len(names))
    camera = cameras[index]
    photo = read_photo(folder, camera, cv2.IMREAD_COLOR)
    mask = read_mask(folder, camera.photo)
    if mask is not None and scene["mask_white"] == "keep":
        photo[mask == 0] = 128

    clouds = read_clouds(folder)
    if mask is not None and scene["mask_white"] == "object" and "splat" in clouds:
        splats = read_opaque_splats(folder)
        clouds["object splats"] = positions_from_rows(splats[splats["object"] == 1])
        del clouds["splat"]
    if (folder / "depth").exists():
        clouds["depth of other photos"] = read_depth_cloud(folder, cameras, index)

    scale = 400 / max(camera.width, camera.height)
    size = (round(camera.width * scale), round(camera.height * scale))
    small_camera = replace(
        camera,
        width=size[0],
        height=size[1],
        intrinsics=np.diag([scale, scale, 1]) @ camera.intrinsics,
    )
    small_photo = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    pictures = [np.vstack([write_text(size[0], camera.photo[-40:]), small_photo])]
    for part, cloud in clouds.items():
        picture = draw_dots(small_photo, cloud, small_camera)
        if part == "object splats" and mask is not None:
            small_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            outline, _ = cv2.findContours(
                small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            cv2.drawContours(picture, outline, -1, (255, 255, 255), 1)
        pictures.append(np.vstack([write_text(size[0], part), picture]))
    tile = np.hstack(pictures)
    return np.vstack([write_text(tile.shape[1], folder.name), tile])


@app.function(
    cpu=(1.0, 1.0),
    memory=(1024, 4096),
    timeout=300,
    max_containers=1,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume.read_only()},
)
def draw_overlay(source: str, shown: list[str]) -> bytes:
    shown = shown or get_scenes(source)[:4]
    tiles = []
    for position, name in enumerate(shown):
        scene, _, photo = name.partition("/")
        share = (position + 0.5) / len(shown)
        tiles.append(
            draw_photo_with_clouds(SCENES / source / scene, photo or None, share)
        )
    sheet = stack_rows(
        tiles, columns=max(1, 1700 // max(tile.shape[1] for tile in tiles))
    )
    scene = read_scene(SCENES / source / shown[0].partition("/")[0])
    credit = f"Photos: {scene['credit']}, {scene['licence']}"
    lines = [write_text(sheet.shape[1], line) for line in (credit, scene["url"])]
    sheet = np.vstack([sheet, *lines])
    for quality in range(88, 20, -4):
        jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        if len(jpeg) < 290_000:
            return jpeg.tobytes()
    raise ValueError("the sheet is over 300 KB, show fewer photos")


@app.function(
    cpu=(1.0, 1.0),
    memory=(512, 2048),
    timeout=300,
    max_containers=4,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume.read_only()},
)
def draw_contact(source: str, scenes: list[str]) -> bytes:
    tiles = []
    for name in scenes:
        folder = SCENES / source / name
        photos = sorted(
            path for path in (folder / "images").rglob("*") if path.is_file()
        )
        shown = np.linspace(0, len(photos) - 1, min(3, len(photos))).astype(int)
        pictures = []
        for index in shown:
            photo = read_image(photos[index], cv2.IMREAD_REDUCED_COLOR_4)
            scale = min(160 / photo.shape[1], 120 / photo.shape[0])
            photo = cv2.resize(photo, None, fx=scale, fy=scale)
            frame = np.full((120, 162, 3), 255, np.uint8)
            frame[: photo.shape[0], : photo.shape[1]] = photo
            pictures.append(frame)
        pictures += [np.full((120, 162, 3), 255, np.uint8)] * (3 - len(pictures))
        kind = read_scene(folder)["kind"]
        label = write_text(486, f"{name} | {kind} | {len(photos)} photos")
        tiles.append(np.vstack([label, np.hstack(pictures)]))
    page = stack_rows(tiles, columns=3)
    return cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@app.function(
    timeout=60,
    max_containers=1,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume.read_only()},
)
def list_scenes(source: str) -> list[str]:
    return get_scenes(source)


@app.local_entrypoint()
def overlay(source: str, out: str, show: str = "") -> None:
    """--show takes scenes or photos, for example room-1,room-2/kf_000010.jpg"""
    sheet = draw_overlay.remote(source, show.split(",") if show else [])
    Path(out).write_bytes(sheet)
    print(f"{out}: {len(sheet) / 1000:.0f} KB")


@app.local_entrypoint()
def contact(source: str, out: str, scenes: str = "") -> None:
    names = scenes.split(",") if scenes else list_scenes.remote(source)
    pages = [list(page) for page in batched(names, 30)]
    drawn = draw_contact.starmap((source, page) for page in pages)
    for number, page in enumerate(drawn, 1):
        path = Path(out) / f"{source}-{number:02d}.jpg"
        path.write_bytes(page)
        print(path)
