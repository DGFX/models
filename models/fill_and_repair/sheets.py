from collections.abc import Sequence
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

CREDIT = (
    "Photos: BlendedMVS, Yao et al., CVPR 2020, CC BY 4.0. "
    "The damage is made up. These examples only test the code."
)


def draw_sheet(
    title: str,
    headings: Sequence[str],
    rows: Sequence[Sequence[Image.Image]],
    cell: int,
) -> bytes:
    """Puts the pictures in a table and returns a JPEG of at most 300 KB."""
    gap = 6
    height = cell * rows[0][0].height // rows[0][0].width
    sheet = Image.new(
        "RGB",
        (len(headings) * (cell + gap) + gap, 62 + len(rows) * (height + gap) + 24),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 8), title, fill="black", font=ImageFont.load_default(18))
    small = ImageFont.load_default(13)
    for column, heading in enumerate(headings):
        left = gap + column * (cell + gap)
        draw.text((left, 40), heading, fill="black", font=small)
        for row, pictures in enumerate(rows):
            smaller = pictures[column].resize((cell, height), Image.Resampling.LANCZOS)
            sheet.paste(smaller, (left, 62 + row * (height + gap)))
    draw.text((gap, sheet.height - 22), CREDIT, fill="black", font=small)

    for quality in range(92, 30, -4):
        content = BytesIO()
        sheet.save(content, "jpeg", quality=quality, optimize=True)
        if content.tell() < 300_000:
            return content.getvalue()
    raise ValueError(f"{title} does not fit into 300 KB. Take fewer rows.")
