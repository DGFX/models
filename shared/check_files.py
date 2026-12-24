import io
import struct
import tempfile
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from shared.checks import Checks
from shared.converter import read_splat, run_converter, write_splat
from shared.splats import (
    MAX_FILE_BYTES,
    POSITION,
    ROTATION,
    SIZE,
    Splat,
    SplatFileError,
    build_splat,
    read_ply,
    write_ply,
)

SAMPLES = (
    "https://raw.githubusercontent.com/playcanvas/splat-transform/"
    "6a750f9a468ec3560a86a37d137d4132f6167938/test/fixtures/splat/"
)
DEPTH_IN_SAMPLE = {
    "minimal.splat": -1,
    "minimal.ksplat": -1,
    "minimal-v2.spz": -1,
    "minimal-v3.spz": 1,
    "minimal-v4.spz": 1,
}


def example_splat(count: int) -> Splat:
    random = np.random.default_rng(1)
    splat = build_splat(
        random.normal(size=(count, 3)),
        random.normal(-4, 0.5, (count, 3)),
        random.normal(size=(count, 4)),
        random.normal(size=count),
        random.normal(0, 0.2, (count, 16, 3)),
    )
    fields = [*splat.table.dtype.descr, ("segment", "<f4"), ("source_id", "<u4")]
    table = np.zeros(count, np.dtype(fields))
    for name in splat.names:
        table[name] = splat.table[name]
    table["segment"] = random.normal(size=count)
    table["source_id"] = random.integers(0, 2**32, count)
    return Splat(table, ("comment made by hand",)).with_drawing("antialiased")


def check_round_trip(checks: Checks, folder: Path) -> None:
    splat = example_splat(2000)
    write_ply(folder / "ours.ply", splat)
    run_converter(folder / "ours.ply", folder / "theirs.ply")
    theirs = read_ply(folder / "theirs.ply")
    changed = [
        name
        for name in splat.names
        if splat.table[name].tobytes() != theirs.table[name].tobytes()
    ]
    opacity_error = np.abs(splat.opacities() - theirs.opacities()).max()
    checks.expect(
        changed == ["opacity"] and opacity_error < 1e-6,
        "the official converter finds every value of our PLY bit for bit, two extra "
        "properties included, except opacity, which it computes anew: "
        f"off by {opacity_error:.0e}",
    )
    checks.expect(
        sorted(theirs.notes) == sorted(splat.notes),
        "the converter keeps our comments, the drawing setting among them",
    )
    write_ply(folder / "again.ply", theirs)
    checks.expect(
        (folder / "again.ply").read_bytes() == (folder / "theirs.ply").read_bytes(),
        "a PLY written by the converter has the same bytes after our reader and writer",
    )


def check_foreign_layout(checks: Checks, folder: Path) -> None:
    fields = [
        ("double", "d", "z"),
        ("uchar", "B", "red"),
        ("float", "f", "x"),
        ("float", "f", "y"),
        *(("float", "f", name) for name in ("f_dc_2", "f_dc_1", "f_dc_0")),
        ("char", "b", "level"),
        ("short", "h", "\xc4\x85"),
        ("ushort", "H", "column"),
        ("int", "i", "group"),
        ("uint", "I", "id"),
        *(("float", "f", name) for name in ("opacity", *SIZE, *ROTATION)),
    ]
    rows = [
        [index if code in "bBhHiI" else index / 7 for _, code, _ in fields]
        for index in range(100)
    ]
    header = "\n".join(
        [
            "ply",
            "format binary_big_endian 1.0",
            "comment caf\xe9 \xc4\x85 \xc3\x85 \x0c end",
            "obj_info scan 12",
            "element vertex 100",
            *(f"property {kind} {name}" for kind, _, name in fields),
            "end_header\n",
        ]
    ).encode("latin-1")
    packing = ">" + "".join(code for _, code, _ in fields)
    data = header + b"".join(struct.pack(packing, *row) for row in rows)
    (folder / "foreign.ply").write_bytes(data)
    splat = read_ply(folder / "foreign.ply")
    write_ply(folder / "foreign-again.ply", splat)
    checks.expect(
        (folder / "foreign-again.ply").read_bytes() == data
        and np.allclose(splat.columns(POSITION)[7], 1),
        "a big-endian PLY with all eight number types in mixed order, Polish letters "
        "and a form feed in its header keeps every byte",
    )


def check_sharp_layout(checks: Checks, folder: Path) -> None:
    tables = "".join(
        f"element {name} {count}\nproperty {kind} {name}\n"
        for name, kind, count in (
            ("extrinsic", "float", 16),
            ("intrinsic", "float", 9),
            ("image_size", "uint", 2),
            ("frame", "int", 2),
            ("disparity", "float", 2),
            ("color_space", "uchar", 1),
            ("version", "uchar", 3),
        )
    )
    header, body = (folder / "ours.ply").read_bytes().split(b"end_header\n", 1)
    (folder / "sharp.ply").write_bytes(
        header + tables.encode() + b"end_header\n" + body + bytes(128)
    )
    run_converter(folder / "sharp.ply", folder / "sharp-theirs.ply")
    theirs = read_ply(folder / "sharp-theirs.ply")
    splat = read_splat(folder / "sharp.ply")
    shape = [*POSITION, *SIZE, *ROTATION]
    checks.expect(
        splat.table.tobytes() == body
        and splat.columns(shape).tobytes() == theirs.columns(shape).tobytes(),
        "a splat with the seven tables about the camera that Apple's ml-sharp puts "
        f"behind it: we and the converter find the same {len(splat)} splats",
    )


def check_samples(checks: Checks, folder: Path) -> None:
    def fetch_and_read(name: str) -> Splat:
        with urllib.request.urlopen(SAMPLES + name, timeout=60) as response:
            (folder / name).write_bytes(response.read())
        return read_splat(folder / name)

    with ThreadPoolExecutor(4) as pool:
        for (name, depth), splat in zip(
            DEPTH_IN_SAMPLE.items(),
            pool.map(fetch_and_read, DEPTH_IN_SAMPLE),
            strict=True,
        ):
            known_positions = [[-1, 0, depth], [0, 0, depth], [-1, 0, 0], [0, 0, 0]]
            checks.expect(
                len(splat) == 4
                and np.allclose(splat.columns(POSITION), known_positions, atol=0.01)
                and np.allclose(np.exp(splat.columns(SIZE)), 0.1, atol=0.005)
                and np.allclose(splat.opacities(), 0.9, atol=0.005),
                f"{name}, a sample of the converter's authors, "
                "gives the four splats it is known to hold",
            )


def check_other_formats(checks: Checks, folder: Path) -> None:
    splat = example_splat(500)

    def there_and_back(suffix: str) -> Splat:
        write_splat(folder / f"copy{suffix}", splat)
        return read_splat(folder / f"copy{suffix}")

    formats = (".compressed.ply", ".sog", ".spz")
    with ThreadPoolExecutor(3) as pool:
        for suffix, copy in zip(
            formats, pool.map(there_and_back, formats), strict=True
        ):
            distance = np.abs(
                copy.columns(POSITION)[:, None] - splat.columns(POSITION)[None]
            ).max(axis=2)
            nearest = distance.argmin(axis=1)
            position_error = distance.min(axis=1).max()
            opacity_error = np.abs(copy.opacities() - splat.opacities()[nearest]).max()
            checks.expect(
                len(copy) == len(splat)
                and len(set(nearest)) == len(splat)
                and position_error < 0.01
                and opacity_error < 0.01
                and copy.drawing == splat.drawing,
                f"{suffix} out and in again keeps all {len(copy)} splats and "
                f"the drawing setting {copy.drawing}: "
                f"position off by at most {position_error:.4f} in a cloud 7 wide, "
                f"opacity by {opacity_error:.4f}",
            )


def broken_files(folder: Path) -> dict[str, bytes | int]:
    whole = (folder / "ours.ply").read_bytes()
    header, body = whole.split(b"end_header\n", 1)
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("meta.json", "{}")
    noise = np.random.default_rng(2).bytes(5000)
    return {
        "empty.ply": b"",
        "picture.ply": b"\x89PNG\r\n\x1a\n" + noise,
        "endless-header.ply": b"ply\n" + b"comment x\n" * 50_000,
        "text.ply": whole.replace(b"binary_little_endian", b"ascii"),
        "cut-off.ply": whole[:-100],
        "too-long.ply": whole + b"extra",
        "trillion-splats.ply": whole.replace(b"vertex 2000", b"vertex 999999999999"),
        "negative.ply": whole.replace(b"vertex 2000", b"vertex -5"),
        "no-splats.ply": header.replace(b"vertex 2000", b"vertex 0") + b"end_header\n",
        "no-opacity.ply": whole.replace(b"float opacity", b"float opaciti"),
        "wrong-colours.ply": whole.replace(b"f_rest_44", b"f_rest_99"),
        "twice-x.ply": whole.replace(b"property float y\n", b"property float x\n"),
        "camera-first.ply": whole.replace(
            b"element vertex", b"element camera 1\nproperty int id\nelement vertex"
        )
        + bytes(4),
        "mesh.ply": header
        + b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        + body,
        "five-gigabytes.ply": MAX_FILE_BYTES + 1024**3,
        "five-gigabytes.sog": MAX_FILE_BYTES + 1024**3,
        "noise.sog": noise,
        "empty-archive.sog": packed.getvalue(),
        "noise.spz": noise,
        "noise.ksplat": noise,
        "noise.splat": noise[:4999],
        "program.mjs": b"process.exit(0)",
    }


def spz_bomb(splats: int) -> bytes:
    zeros = bytes(4 * 1024**2)
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    header = struct.pack("<4sII4B", b"NGSP", 2, splats, 0, 12, 0, 0)
    start = packer.compress(header + zeros) + packer.flush(zlib.Z_FULL_FLUSH)
    block = packer.compress(zeros) + packer.flush(zlib.Z_FULL_FLUSH)
    gzip_header = b"\x1f\x8b\x08" + bytes(7)
    return gzip_header + start + block * (splats * 19 // len(zeros)) + packer.flush()


def check_limits(checks: Checks, folder: Path) -> None:
    (folder / "bomb.spz").write_bytes(spz_bomb(300_000_000))

    def sentence_for(name: str, limits: dict[str, int]) -> str:
        try:
            run_converter(folder / name, folder / f"{name}-out.ply", **limits)
        except SplatFileError as error:
            return str(error)
        return "NOT REFUSED"

    with ThreadPoolExecutor(2) as pool:
        memory = pool.submit(sentence_for, "bomb.spz", {"max_memory_bytes": 2 * 10**8})
        disk = pool.submit(sentence_for, "ours.ply", {"max_output_bytes": 10**5})
        checks.expect(
            "memory" in memory.result(),
            f"5 MB that unpack to 6 GB, with 0.2 GB of memory: {memory.result()}",
        )
        checks.expect(
            "too large" in disk.result(),
            f"a result of 0.5 MB with 0.1 MB allowed: {disk.result()}",
        )


def check_broken_files(checks: Checks, folder: Path) -> None:
    files = broken_files(folder)
    for name, content in files.items():
        if isinstance(content, int):
            with (folder / name).open("wb") as file:
                file.truncate(content)
        else:
            (folder / name).write_bytes(content)

    def sentence_for(name: str) -> str:
        try:
            splat = read_splat(folder / name)
        except SplatFileError as error:
            return str(error)
        return f"NOT REFUSED, {len(splat)} splats"

    with ThreadPoolExecutor(4) as pool:
        for name, sentence in zip(files, pool.map(sentence_for, files), strict=True):
            checks.expect(
                not sentence.startswith("NOT") and "\n" not in sentence,
                f"{name}: {sentence}",
            )


def check_all() -> Checks:
    checks = Checks()
    with tempfile.TemporaryDirectory(prefix="check-files-") as name:
        folder = Path(name)
        scratch = folder / "scratch"
        scratch.mkdir()
        tempfile.tempdir = str(scratch)
        check_round_trip(checks, folder)
        check_foreign_layout(checks, folder)
        check_sharp_layout(checks, folder)
        check_broken_files(checks, folder)
        check_limits(checks, folder)
        check_samples(checks, folder)
        check_other_formats(checks, folder)
        checks.expect(
            not any(scratch.iterdir()) and not any(folder.glob("splat-*")),
            "nothing is left behind in the temporary folder",
        )
    return checks


def main() -> None:
    check_all().finish()
