import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SHEET_WIDTH = 1600
MAX_SHEET_BYTES = 300_000
OUTLINE = (255, 0, 200)


class PictureError(Exception):
    pass


@dataclass(frozen=True)
class SheetRow:
    caption: str
    tiles: tuple[np.ndarray | str, ...]
    mask: np.ndarray | None


def open_picture(path: Path, mode: str) -> tuple[np.ndarray, bool]:
    if not path.is_file():
        raise PictureError(f"{path.name} is not there")
    try:
        with Image.open(path) as picture:
            picture.load()
            opacity = picture.convert("RGBA").getchannel("A").getextrema()
            return np.array(picture.convert(mode)), opacity == (255, 255)
    except Exception as error:
        raise PictureError(
            f"{path.name} is broken or not a picture ({type(error).__name__})"
        ) from error


def read_picture(path: Path) -> np.ndarray:
    picture, opaque = open_picture(path, "RGB")
    if not opaque:
        raise PictureError(
            f"{path.name} has see-through pixels, put it on a background first"
        )
    if min(picture.shape[:2]) < 32:
        raise PictureError(f"{path.name} is smaller than 32 pixels")
    return picture


def read_mask(path: Path) -> np.ndarray:
    mask, _ = open_picture(path, "L")
    if not (mask > 127).any():
        raise PictureError(f"{path.name} marks no pixel")
    return mask > 127


def read_depth(path: Path) -> np.ndarray:
    if not path.is_file():
        raise PictureError(f"{path.name} is not there")
    try:
        depth = np.load(path, allow_pickle=False)
        return depth.astype(np.float32, casting="same_kind")
    except Exception as error:
        raise PictureError(
            f"{path.name} is broken or not a depth map ({type(error).__name__})"
        ) from error


def refuse_other_size(
    picture: np.ndarray, size: tuple[int, int] | None, name: str
) -> None:
    height, width = picture.shape[:2]
    if picture.ndim not in (2, 3) or (size is not None and (width, height) != size):
        expected = "" if size is None else f", expected are {size[0]} x {size[1]}"
        raise PictureError(f"{name} has {width} x {height} pixels{expected}")


def outlined(tile: Image.Image, mask: np.ndarray) -> Image.Image:
    inside = Image.fromarray(mask).convert("L").resize(tile.size)
    inside = inside.point(lambda value: 255 if value > 127 else 0)
    edge = ImageChops.subtract(inside, inside.filter(ImageFilter.MinFilter(3)))
    return Image.composite(Image.new("RGB", tile.size, OUTLINE), tile, edge)


def wrapped(sentence: str, font: ImageFont.FreeTypeFont, width: int) -> str:
    lines = [""]
    for word in sentence.split():
        longer = f"{lines[-1]} {word}".strip()
        if font.getlength(longer) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = longer
    return "\n".join(lines)


def draw_tile(
    content: np.ndarray | str, mask: np.ndarray | None, width: int
) -> Image.Image:
    if isinstance(content, str):
        tile = Image.new("RGB", (width, width * 2 // 3), (225, 225, 225))
        font = ImageFont.load_default(16)
        ImageDraw.Draw(tile).text(
            (12, 12), wrapped(content, font, width - 24), (150, 0, 0), font
        )
        return tile
    picture = Image.fromarray(content)
    picture.thumbnail((width, width), Image.Resampling.LANCZOS)
    return picture if mask is None else outlined(picture, mask)


def draw_sheet(title: str, columns: Sequence[str], rows: Sequence[SheetRow]) -> bytes:
    gap = 8
    width = (SHEET_WIDTH - gap * (len(columns) + 1)) // len(columns)
    drawn = [
        [
            draw_tile(tile, None if column == "Input" else row.mask, width)
            for column, tile in zip(columns, row.tiles, strict=True)
        ]
        for row in rows
    ]
    heights = [max(tile.height for tile in tiles) for tiles in drawn]
    sheet = Image.new(
        "RGB", (SHEET_WIDTH, 60 + sum(height + 34 for height in heights)), "white"
    )
    pen = ImageDraw.Draw(sheet)
    pen.text((gap, 6), title, "black", ImageFont.load_default(15))
    for number, column in enumerate(columns):
        pen.text(
            (gap + number * (width + gap), 32),
            column,
            "black",
            ImageFont.load_default(18),
        )
    top = 60
    for row, tiles, height in zip(rows, drawn, heights, strict=True):
        pen.text((gap, top), row.caption, "black", ImageFont.load_default(15))
        for number, tile in enumerate(tiles):
            sheet.paste(tile, (gap + number * (width + gap), top + 22))
        top += height + 34
    return small_jpeg(sheet)


def small_jpeg(sheet: Image.Image) -> bytes:
    data = b""
    for quality in range(92, 20, -8):
        file = io.BytesIO()
        sheet.save(file, "JPEG", quality=quality, optimize=True)
        data = file.getvalue()
        if len(data) < MAX_SHEET_BYTES:
            break
    return data
