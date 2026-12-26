import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

import modal
from modal.workspace import Workspace

from shared.gpu_runs import (
    MAX_MONTH_USD,
    MAX_RUN_USD,
    add_gpu_run,
    write_actual_costs,
)
from shared.spend import (
    PROJECT,
    BudgetError,
    Reservation,
    open_ledger,
    read_bill,
    reserve,
    settle,
)

STARTUP_MINUTES = 5
GPU_PRICES = {
    "T4": "gpu_hour_cost_t4",
    "L4": "gpu_hour_cost_l4",
    "A10": "gpu_hour_cost_a10g",
    "L40S": "gpu_hour_cost_l40s",
    "A100-40GB": "gpu_hour_cost_a100_40gb",
    "A100-80GB": "gpu_hour_cost_a100_80gb",
    "H100": "gpu_hour_cost_h100",
    "H200": "gpu_hour_cost_h200",
}


@dataclass(frozen=True)
class Job:
    name: str
    work: str
    note: str
    expected_minutes: float
    max_minutes: float
    gpu: str = "CPU"
    cores: float = 2
    memory_gib: float = 8
    containers: int = 1
    retries: int = 0

    def hourly_usd(self, prices: Mapping[str, Decimal]) -> Decimal:
        machine_usd = (
            Decimal(self.cores) * prices["cpu_hour_cost"]
            + Decimal(self.memory_gib) * prices["mem_gib_hour_cost"]
        )
        if self.gpu == "CPU":
            return machine_usd
        return machine_usd + prices[GPU_PRICES[self.gpu]]

    def options(self) -> dict[str, Any]:
        memory_mib = int(self.memory_gib * 1024)
        return {
            **({} if self.gpu == "CPU" else {"gpu": self.gpu}),
            "cpu": (self.cores, self.cores),
            "memory": (memory_mib, memory_mib),
            "timeout": int(self.max_minutes * 60),
            "retries": modal.Retries(max_retries=self.retries, initial_delay=0.0),
            "max_containers": self.containers,
            "scaledown_window": 10,
        }


@dataclass
class Checkpoint:
    path: Path
    volume: modal.Volume
    every_seconds: float = 180
    saved_at: float = field(default_factory=time.monotonic)

    def save(self, write: Callable[[Path], object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(f"{self.path.name}.partial")
        write(partial)
        partial.replace(self.path)
        self.volume.commit()
        self.saved_at = time.monotonic()

    def save_when_due(self, write: Callable[[Path], object]) -> None:
        if time.monotonic() - self.saved_at >= self.every_seconds:
            self.save(write)


class FailedInputsError(ExceptionGroup):
    answers: dict[int, Any]


def end_container() -> None:
    print("The time that was reserved for this run is over.", flush=True)
    os._exit(1)


def paid[**P, T](function: Callable[P, T]) -> Callable[P, tuple[T, float]]:
    @wraps(function)
    def run_in_time(*args: P.args, **kwargs: P.kwargs) -> tuple[T, float]:
        seconds_left = float(os.environ["STOP_AT"]) - time.time()
        if seconds_left <= 0:
            raise TimeoutError("The time that was reserved for this run is over.")
        guard = threading.Timer(seconds_left, end_container)
        guard.daemon = True
        guard.start()
        started = time.monotonic()
        try:
            return function(*args, **kwargs), time.monotonic() - started
        finally:
            guard.cancel()

    run_in_time.__dict__["is_paid"] = True
    return run_in_time


def close_run(ledger: modal.Dict, run: str, reservation: Reservation) -> None:
    ledger.put(run, reservation)
    write_actual_costs({run: reservation.usd})


def run_job(job: Job, function: modal.Function, inputs: Iterable[tuple]) -> list[Any]:
    if not getattr(function._raw_f_, "is_paid", False) or function._spec_.gpus:
        raise BudgetError(
            f"{job.name}: put @paid under @app.function and name the GPU in the Job, "
            "not in @app.function."
        )
    now = datetime.now(UTC)
    run = f"{PROJECT}-{job.name}-{now:%m%d-%H%M%S}-{uuid4().hex[:8]}"
    container_usd = job.hourly_usd(Workspace.from_context().billing.rates())
    hourly_usd = container_usd * job.containers
    expected_usd = hourly_usd * Decimal(job.expected_minutes) / 60
    worst_usd = hourly_usd * Decimal(job.max_minutes + STARTUP_MINUTES) / 60
    print(
        f"{run}\n"
        f"  {job.containers} x {job.gpu} with {job.cores:g} cores and "
        f"{job.memory_gib:g} GiB: {hourly_usd:.4f} USD per hour, "
        f"prices read from Modal on {now:%Y-%m-%d}\n"
        f"  expected: {job.expected_minutes:g} minutes, {expected_usd:.4f} USD\n"
        f"  at worst: {job.max_minutes + STARTUP_MINUTES:g} minutes, "
        f"{worst_usd:.4f} USD"
    )
    if worst_usd > MAX_RUN_USD:
        raise BudgetError(
            f"This run could cost {worst_usd:.2f} USD. The limit is {MAX_RUN_USD} USD."
        )
    ledger = open_ledger()
    billed = read_bill()
    settle(ledger, billed)
    reservation = Reservation(job.work, job.gpu, now, hourly_usd, worst_usd)
    others_usd = reserve(ledger, run, reservation, billed)
    print(f"  this month without it: {others_usd:.2f} of {MAX_MONTH_USD} USD")
    add_gpu_run(run, now, job.work, job.gpu, expected_usd, job.note)

    answers = None
    try:
        with modal.enable_output(), function.app.run(name=run, detach=True) as app:
            app.set_tags({"project": PROJECT, "work": job.work.replace(" ", "_")})
            stop_at = time.time() + job.max_minutes * 60
            limited = function.with_options(
                **job.options(), env={"STOP_AT": str(stop_at)}
            )
            answers = list(limited.starmap(inputs, return_exceptions=True))
    except Exception:
        close_run(ledger, run, reservation.closed())
        raise
    if answers is None:
        sys.exit(f"{run} goes on without this process. Look at `uv run modal-spend`.")

    closed = reservation.closed()
    failures = [answer for answer in answers if isinstance(answer, Exception)]
    if not failures:
        hours = Decimal(sum(seconds for _, seconds in answers)) / 3600
        closed = replace(closed, usd=container_usd * hours)
    close_run(ledger, run, closed)
    print(f"{run}: about {closed.usd:.4f} USD, expected were {expected_usd:.4f}")
    if failures:
        error = FailedInputsError(
            f"{len(failures)} of {len(answers)} inputs of {run} failed, and `answers` "
            "of this error holds the others by their place in the input",
            failures,
        )
        error.answers = {
            place: answer[0]
            for place, answer in enumerate(answers)
            if not isinstance(answer, Exception)
        }
        raise error
    return [value for value, _ in answers]
