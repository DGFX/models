import json
import os
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

INPUT = Path("/input")
OUTPUT = Path("/output")
WORK = Path("/tmp/work")
NOBODY = 65534
SECONDS_BETWEEN_REPORTS = 2
SECONDS_BETWEEN_LOOKS = 0.1
LEAST_MEMORY_LEFT = 0.1
TOO_SLOW = "This run took too long and was stopped. Try a smaller file."
TOO_HUNGRY = "This file needs more memory than we have. Try a smaller file."


class JobFailed(Exception):
    """Its text is the sentence that the person reads."""


@dataclass(frozen=True)
class Step:
    name: str
    seconds: float


def billed_seconds() -> float:
    return float(Path("/proc/uptime").read_text().split()[0])


def run_locked(
    command: Sequence[str], sentence_on_failure: str, most_seconds: float
) -> str:
    WORK.mkdir(exist_ok=True)
    os.chown(WORK, NOBODY, NOBODY)
    until = time.monotonic() + most_seconds
    child = subprocess.Popen(
        command,
        cwd=WORK,
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(WORK)},
        user=NOBODY,
        group=NOBODY,
        extra_groups=[],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    while True:
        try:
            said, complained = child.communicate(timeout=SECONDS_BETWEEN_LOOKS)
            break
        except subprocess.TimeoutExpired:
            is_late = time.monotonic() > until
            if is_late or share_of_memory_left() < LEAST_MEMORY_LEFT:
                child.kill()
                child.communicate()
                raise JobFailed(TOO_SLOW if is_late else TOO_HUNGRY) from None
    if child.returncode != 0:
        print(complained[-2000:])
        raise JobFailed(sentence_on_failure)
    return said


def share_of_memory_left() -> float:
    lines = Path("/proc/meminfo").read_text().splitlines()
    kib = {
        name: float(rest.split()[0]) for name, rest in (it.split(":") for it in lines)
    }
    return kib["MemAvailable"] / kib["MemTotal"]


def publish(work_name: str, output_name: str) -> int:
    source = os.open(WORK / work_name, os.O_RDONLY | os.O_NOFOLLOW)
    with open(source, "rb") as made:
        info = os.fstat(made.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            raise JobFailed("The result came out empty. Please try again.")
        part = OUTPUT / f"{output_name}.part"
        with part.open("wb") as target:
            shutil.copyfileobj(made, target, 1 << 20)
        part.rename(OUTPUT / output_name)
    return info.st_size


class Progress:
    def __init__(self, steps: Sequence[Step], most_seconds: float) -> None:
        self.steps = steps
        self.most_seconds = most_seconds
        self.at = 0
        self.began = time.monotonic()
        self.seconds_before = 0.0
        self.is_over = threading.Event()
        self.lock = threading.Lock()
        self.reporter = threading.Thread(target=self.report_until_over, daemon=True)

    def __enter__(self) -> Self:
        self.refuse_second_start()
        self.report()
        self.reporter.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.is_over.set()
        self.reporter.join()
        self.report()

    def refuse_second_start(self) -> None:
        report = OUTPUT / "progress.json"
        if report.exists():
            self.seconds_before = json.loads(report.read_text())["seconds"]
            raise JobFailed(
                "The run was interrupted before it was done. Please try again, "
                "and take a smaller file if it happens twice."
            )

    def run(self, command: Sequence[str], sentence_on_failure: str) -> str:
        seconds_left = self.most_seconds - self.seconds
        return run_locked(command, sentence_on_failure, seconds_left)

    def begin(self, name: str) -> None:
        self.at = next(at for at, step in enumerate(self.steps) if step.name == name)
        self.began = time.monotonic()
        self.report()

    def report(self) -> None:
        step = self.steps[self.at]
        total = sum(step.seconds for step in self.steps)
        done = sum(step.seconds for step in self.steps[: self.at])
        in_step = min(time.monotonic() - self.began, 0.95 * step.seconds)
        text = json.dumps(
            {
                "step": step.name,
                "progress": round((done + in_step) / total, 3),
                "seconds": self.seconds,
                "has_input_view": (OUTPUT / "input-view").exists(),
            }
        )
        with self.lock:
            part = OUTPUT / "progress.json.part"
            part.write_text(text)
            part.rename(OUTPUT / "progress.json")
            subprocess.run(["sync", str(OUTPUT)], check=False)

    def report_until_over(self) -> None:
        while not self.is_over.wait(SECONDS_BETWEEN_REPORTS):
            self.report()

    @property
    def seconds(self) -> float:
        return round(self.seconds_before + billed_seconds(), 2)


def finish_job(
    steps: Sequence[Step], most_seconds: float, work: Callable[[Progress], dict]
) -> dict:
    progress = Progress(steps, most_seconds)
    try:
        with progress:
            answer = work(progress)
    except JobFailed as failure:
        answer = {"error": str(failure)}
    return answer | {"seconds": progress.seconds}
