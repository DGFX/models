import os
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from shared.splats import (
    MAX_FILE_BYTES,
    Splat,
    SplatFileError,
    free_bytes,
    read_ply,
    read_ply_header,
    write_ply,
)

REPO = Path(__file__).parent.parent
READABLE = (".compressed.ply", ".ply", ".sog", ".spz", ".splat", ".ksplat")
WRITABLE = (".compressed.ply", ".sog", ".spz")
MAX_MEMORY_BYTES = 6 * 1024**3
MAX_SECONDS = 600


def format_of(path: Path, formats: tuple[str, ...]) -> str:
    for suffix in formats:
        if path.name.lower().endswith(suffix):
            return suffix
    raise SplatFileError(f"{path.name} is none of these formats: {', '.join(formats)}.")


def memory_bytes(process_id: int) -> int:
    pages = Path(f"/proc/{process_id}/statm").read_text().split()[1]
    return int(pages) * resource.getpagesize()


def reason_for_failure(output: str) -> str:
    for line in output.splitlines():
        if line.strip().startswith("✗ Error: "):
            return line.strip().removeprefix("✗ Error: ")[:200].rstrip(".")
    return "it is damaged or not what its name says"


def run_converter(
    source: Path,
    target: Path,
    max_memory_bytes: int = MAX_MEMORY_BYTES,
    max_output_bytes: int = MAX_FILE_BYTES,
) -> None:
    program = shutil.which(
        "splat-transform",
        path=f"{REPO / 'node_modules' / '.bin'}{os.pathsep}{os.environ['PATH']}",
    )
    if program is None:
        raise SplatFileError("The converter is not installed. Run `pnpm install`.")
    output_bytes = min(free_bytes(target.parent), max_output_bytes)
    if output_bytes <= 0:
        raise SplatFileError("There is no room on the disk to convert this file.")

    deadline = time.monotonic() + MAX_SECONDS
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            [program, "--quiet", "--gpu", "cpu", str(source), str(target)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=output,
            start_new_session=True,
        )
        resource.prlimit(
            process.pid, resource.RLIMIT_FSIZE, (output_bytes, output_bytes)
        )
        try:
            while process.poll() is None and not target.exists():
                if memory_bytes(process.pid) > max_memory_bytes:
                    raise SplatFileError(
                        "The converter was stopped because this file needs more than "
                        f"{max_memory_bytes / 1e9:.1f} GB of memory."
                    )
                if time.monotonic() > deadline:
                    raise SplatFileError(
                        f"The converter was stopped after {MAX_SECONDS // 60} minutes."
                    )
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        output.seek(0)
        errors = output.read().decode("utf-8", "replace")
    if not target.exists():
        raise SplatFileError(
            f"The converter could not read this file: {reason_for_failure(errors)}."
        )


def read_splat(path: Path) -> Splat:
    suffix = format_of(path, READABLE)
    if suffix == ".ply":
        tables = [element.name for element in read_ply_header(path).elements]
        if "chunk" not in tables:
            return read_ply(path)
        suffix = ".compressed.ply"
    if not path.is_file():
        raise SplatFileError(f"{path.name} cannot be opened.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise SplatFileError(
            f"The file has {path.stat().st_size / 1e9:.1f} GB. "
            f"The limit is {MAX_FILE_BYTES / 1e9:.1f} GB."
        )
    with tempfile.TemporaryDirectory(prefix="splat-") as folder:
        source = Path(folder) / f"source{suffix}"
        source.symlink_to(path.resolve())
        plain = Path(folder) / "plain.ply"
        run_converter(source, plain)
        return read_ply(plain)


def write_splat(path: Path, splat: Splat) -> None:
    if path.name.lower().endswith(".ply") and not path.name.lower().endswith(
        ".compressed.ply"
    ):
        write_ply(path, splat)
        return
    suffix = format_of(path, WRITABLE)
    with tempfile.TemporaryDirectory(prefix="splat-", dir=path.parent) as folder:
        plain = Path(folder) / "plain.ply"
        write_ply(plain, splat)
        target = Path(folder) / f"target{suffix}"
        run_converter(plain, target)
        target.replace(path)
