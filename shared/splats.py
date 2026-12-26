import math
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured

PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}
PLY_TYPE_NAMES = {
    "i1": "char",
    "u1": "uchar",
    "i2": "short",
    "u2": "ushort",
    "i4": "int",
    "u4": "uint",
    "f4": "float",
    "f8": "double",
}
BYTE_ORDERS = {"binary_little_endian": "<", "binary_big_endian": ">"}
MAX_HEADER_BYTES = 128 * 1024
MAX_FILE_BYTES = 4 * 1024**3
DISK_RESERVE_BYTES = 1024**3

POSITION = ("x", "y", "z")
SIZE = ("scale_0", "scale_1", "scale_2")
ROTATION = ("rot_0", "rot_1", "rot_2", "rot_3")
BASE_COLOUR = ("f_dc_0", "f_dc_1", "f_dc_2")
FLAT_WAVE = math.sqrt(1 / (4 * math.pi))
DRAWING_NOTE = "comment drawing setting: "
ANTIALIASED_MARKS = (
    "comment splatrendermode: mip",
    "comment postshot.anti_aliasing=1",
)


class SplatFileError(Exception):
    pass


@dataclass(frozen=True)
class PlyElement:
    name: str
    count: int
    dtype: np.dtype


@dataclass(frozen=True)
class PlyHeader:
    elements: tuple[PlyElement, ...]
    notes: tuple[str, ...]
    size: int


@dataclass(frozen=True)
class Splat:
    table: np.ndarray
    notes: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.table)

    @property
    def names(self) -> tuple[str, ...]:
        return self.table.dtype.names or ()

    @property
    def view_colour(self) -> tuple[str, ...]:
        count = sum(name.startswith("f_rest_") for name in self.names)
        return tuple(f"f_rest_{index}" for index in range(count))

    @property
    def drawing(self) -> str | None:
        for note in self.notes:
            if note.startswith(DRAWING_NOTE):
                return note.removeprefix(DRAWING_NOTE).strip()
        is_marked = any(note.lower() in ANTIALIASED_MARKS for note in self.notes)
        return "antialiased" if is_marked else None

    def columns(self, names: Sequence[str]) -> np.ndarray:
        return structured_to_unstructured(self.table[list(names)], dtype=np.float32)

    def opacities(self) -> np.ndarray:
        if "opacity_linear" in self.names:
            return self.columns(["opacity_linear"])[:, 0]
        with np.errstate(over="ignore"):
            return 1 / (1 + np.exp(-self.columns(["opacity"])[:, 0]))

    def harmonics(self) -> np.ndarray:
        base = self.columns(BASE_COLOUR)[:, None, :]
        if not self.view_colour:
            return base
        by_channel = self.columns(self.view_colour).reshape(len(self), 3, -1)
        return np.concatenate([base, by_channel.transpose(0, 2, 1)], axis=1)

    def with_columns(self, names: Sequence[str], values: np.ndarray) -> "Splat":
        table = self.table.copy()
        for index, name in enumerate(names):
            table[name] = values[:, index]
        return replace(self, table=table)

    def with_drawing(self, setting: str) -> "Splat":
        notes = [
            note
            for note in self.notes
            if not note.startswith(DRAWING_NOTE)
            and note.lower() not in ANTIALIASED_MARKS
        ]
        if setting == "antialiased":
            notes.append("comment SplatRenderMode: mip")
        return replace(self, notes=(*notes, DRAWING_NOTE + setting))

    def with_rows_of(self, other: "Splat") -> "Splat":
        rows = np.zeros(len(other), self.table.dtype)
        for name in self.names:
            if name in other.names:
                rows[name] = other.table[name]
        return replace(self, table=np.concatenate([self.table, rows]))


def build_splat(
    positions: np.ndarray,
    log_sizes: np.ndarray,
    rotations: np.ndarray,
    opacity_logits: np.ndarray,
    harmonics: np.ndarray,
) -> Splat:
    count = len(positions)
    view_colour = harmonics[:, 1:].transpose(0, 2, 1).reshape(count, -1)
    groups = [
        (POSITION, positions),
        (BASE_COLOUR, harmonics[:, 0]),
        ([f"f_rest_{index}" for index in range(view_colour.shape[1])], view_colour),
        (["opacity"], opacity_logits.reshape(count, 1)),
        (SIZE, log_sizes),
        (ROTATION, rotations),
    ]
    names = [name for group, _ in groups for name in group]
    values = np.concatenate([values for _, values in groups], axis=1, dtype="<f4")
    table = values.view(np.dtype([(name, "<f4") for name in names]))[:, 0]
    return Splat(table)


def parse_element(words: list[str]) -> tuple[str, int]:
    if len(words) != 3 or not re.fullmatch(r"\d{1,12}", words[2]):
        raise SplatFileError("The header of this PLY has a broken element line.")
    if words[1] == "face":
        raise SplatFileError("This PLY holds a mesh, not a splat.")
    return words[1], int(words[2])


def parse_property(words: list[str], byte_order: str) -> tuple[str, str]:
    if len(words) != 3 or words[1] not in PLY_TYPES:
        raise SplatFileError(
            "This PLY has a property that is a list or has an unknown type, "
            "which splat files never have."
        )
    return words[2], byte_order + PLY_TYPES[words[1]]


def parse_ply_header(start: bytes) -> PlyHeader:
    if not re.match(rb"ply\s*\n", start):
        raise SplatFileError("This is not a PLY file.")
    end = re.search(rb"\nend_header[ \t]*\r?\n", start)
    if end is None:
        raise SplatFileError("The header of this PLY has no end.")

    byte_order = ""
    notes = []
    fields_by_element: dict[str, list[tuple[str, str]]] = {}
    counts = {}
    for raw_line in start[: end.start()].split(b"\n")[1:]:
        line = raw_line.removesuffix(b"\r").decode("latin-1")
        words = [word.decode("latin-1") for word in raw_line.split()]
        match words[:1]:
            case ["format"]:
                if words[1:2] == ["ascii"]:
                    raise SplatFileError(
                        "This PLY is stored as text. Save it as a binary PLY."
                    )
                byte_order = BYTE_ORDERS.get(" ".join(words[1:2]), "")
            case ["comment" | "obj_info"]:
                notes.append(line)
            case ["element"]:
                name, count = parse_element(words)
                counts[name] = count
                fields_by_element[name] = []
            case ["property"] if counts and byte_order:
                fields = fields_by_element[next(reversed(fields_by_element))]
                fields.append(parse_property(words, byte_order))
            case []:
                pass
            case _:
                raise SplatFileError(
                    f"The header of this PLY has a line that does not belong there: "
                    f"{line[:60]!r}."
                )
    if not byte_order:
        raise SplatFileError("The header of this PLY names no known byte order.")

    try:
        elements = tuple(
            PlyElement(name, counts[name], np.dtype(fields))
            for name, fields in fields_by_element.items()
        )
    except ValueError as error:
        raise SplatFileError("This PLY names the same property twice.") from error
    return PlyHeader(elements, tuple(notes), end.end())


def read_ply_header(path: Path) -> PlyHeader:
    try:
        with path.open("rb") as file:
            start = file.read(MAX_HEADER_BYTES)
        file_bytes = path.stat().st_size
    except OSError as error:
        raise SplatFileError(f"{path.name} cannot be opened.") from error
    if file_bytes > MAX_FILE_BYTES:
        raise SplatFileError(
            f"The file has {file_bytes / 1e9:.1f} GB. "
            f"The limit is {MAX_FILE_BYTES / 1e9:.1f} GB."
        )

    header = parse_ply_header(start)
    needed_bytes = header.size + sum(
        element.count * element.dtype.itemsize for element in header.elements
    )
    if file_bytes < needed_bytes:
        raise SplatFileError(
            f"The file is cut off: it should have {needed_bytes:,} bytes "
            f"and has {file_bytes:,}."
        )
    if file_bytes > needed_bytes:
        raise SplatFileError(
            f"The file has {file_bytes - needed_bytes:,} bytes more "
            "than its header announces."
        )
    return header


def refuse_other_tables(header: PlyHeader) -> None:
    if [element.name for element in header.elements[:1]] != ["vertex"]:
        raise SplatFileError(
            "This PLY is not a 3D Gaussian splat, it does not start with a table "
            "named vertex."
        )
    vertex = header.elements[0]
    if vertex.count == 0:
        raise SplatFileError("The file holds no splats.")

    names = vertex.dtype.names or ()
    opacity = "opacity_linear" if "opacity_linear" in names else "opacity"
    rest = [name for name in names if name.startswith("f_rest_")]
    needed = [*POSITION, *BASE_COLOUR, opacity, *SIZE, *ROTATION]
    missing = [name for name in needed if name not in names]
    if missing:
        raise SplatFileError(
            f"This PLY is not a 3D Gaussian splat, it has no {missing[0]}."
        )
    if set(rest) != {f"f_rest_{index}" for index in range(len(rest))} or len(
        rest
    ) not in (0, 9, 24, 45):
        raise SplatFileError(
            f"The file has {len(rest)} f_rest values per splat. "
            "Splats have 0, 9, 24 or 45, numbered from f_rest_0."
        )
    for name in [*needed, *rest]:
        if vertex.dtype[name].kind != "f":
            raise SplatFileError(f"The property {name} is not stored as float.")


def read_ply(path: Path) -> Splat:
    header = read_ply_header(path)
    refuse_other_tables(header)
    vertex = header.elements[0]
    table = np.fromfile(path, vertex.dtype, vertex.count, offset=header.size)
    return Splat(table, header.notes)


def free_bytes(folder: Path) -> int:
    return shutil.disk_usage(folder).free - DISK_RESERVE_BYTES


def write_ply(path: Path, splat: Splat) -> None:
    dtype = splat.table.dtype
    big_endian = any(dtype[name].str[0] == ">" for name in splat.names)
    properties = [
        f"property {PLY_TYPE_NAMES[dtype[name].str[1:]]} {name}" for name in splat.names
    ]
    header = "\n".join(
        [
            "ply",
            f"format binary_{'big' if big_endian else 'little'}_endian 1.0",
            *splat.notes,
            f"element vertex {len(splat)}",
            *properties,
            "end_header",
            "",
        ]
    )
    if splat.table.nbytes > free_bytes(path.parent):
        raise SplatFileError(
            f"There is no room on the disk for {splat.table.nbytes / 1e9:.1f} GB."
        )
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as file:
            file.write(header.encode("latin-1"))
            np.ascontiguousarray(splat.table).tofile(file)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
