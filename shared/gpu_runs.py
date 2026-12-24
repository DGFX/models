import csv
import fcntl
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

LOG = Path(__file__).parent.parent / "gpu_runs.csv"
MAX_RUN_USD = Decimal(10)
MAX_MONTH_USD = Decimal(50)


@dataclass(frozen=True)
class GpuRun:
    started: date
    work: str
    estimate_usd: Decimal
    actual_usd: Decimal | None

    @property
    def month(self) -> str:
        return f"{self.started:%Y-%m}"

    @property
    def cost_usd(self) -> Decimal:
        return self.estimate_usd if self.actual_usd is None else self.actual_usd


def parse_usd(text: str) -> Decimal:
    if not re.fullmatch(r"\d+(\.\d+)?", text):
        raise ValueError(f"{text!r} is not an amount in USD, for example 3.20")
    return Decimal(text)


def read_gpu_runs() -> list[GpuRun]:
    gpu_runs = []
    with LOG.open(newline="") as log:
        rows = csv.DictReader(log, restval="")
        for row in rows:
            try:
                gpu_run = GpuRun(
                    started=date.fromisoformat(row["started"]),
                    work=row["work"],
                    estimate_usd=parse_usd(row["estimate_usd"]),
                    actual_usd=parse_usd(row["actual_usd"])
                    if row["actual_usd"]
                    else None,
                )
            except ValueError as error:
                sys.exit(f"gpu_runs.csv line {rows.line_num}: {error}")
            gpu_runs.append(gpu_run)
    return gpu_runs


def change_log(change: Callable[[list[dict[str, str]]], None]) -> None:
    with LOG.open("r+", newline="") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        reader = csv.DictReader(log, restval="")
        rows = list(reader)
        change(rows)
        log.seek(0)
        log.truncate()
        writer = csv.DictWriter(log, reader.fieldnames or [], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def add_gpu_run(
    run: str, started: date, work: str, gpu: str, estimate_usd: Decimal, note: str
) -> None:
    row = {
        "started": f"{started:%Y-%m-%d}",
        "work": work,
        "gpu": gpu,
        "estimate_usd": f"{estimate_usd:.4f}",
        "actual_usd": "",
        "note": f"{run}: {note}",
    }
    change_log(lambda rows: rows.append(row))


def write_actual_costs(usd_by_run: Mapping[str, Decimal]) -> None:
    def fill_in(rows: list[dict[str, str]]) -> None:
        for row in rows:
            run = row["note"].split(":")[0]
            if run in usd_by_run:
                row["actual_usd"] = f"{usd_by_run[run]:.4f}"

    change_log(fill_in)


def main() -> None:
    gpu_runs = read_gpu_runs()
    usd_by_month = defaultdict[str, Decimal](Decimal)
    usd_by_work = defaultdict[str, Decimal](Decimal)
    for gpu_run in gpu_runs:
        usd_by_month[gpu_run.month] += gpu_run.cost_usd
        usd_by_work[gpu_run.work] += gpu_run.cost_usd

    for month, usd in usd_by_month.items():
        print(f"{month}: {usd} of {MAX_MONTH_USD} USD")
    for work, usd in usd_by_work.items():
        print(f"{work}: {usd} USD")
    print(f"total: {sum(usd_by_work.values())} USD")

    over_limit = []
    for gpu_run in gpu_runs:
        if gpu_run.actual_usd is not None:
            continue
        label = f"{gpu_run.started} {gpu_run.work}"
        if gpu_run.estimate_usd > MAX_RUN_USD:
            over_limit.append(
                f"{label}: {gpu_run.estimate_usd} USD is over "
                f"{MAX_RUN_USD} USD for one run"
            )
        if usd_by_month[gpu_run.month] > MAX_MONTH_USD:
            over_limit.append(
                f"{label}: this run brings {gpu_run.month} over {MAX_MONTH_USD} USD"
            )
    if over_limit:
        sys.exit("\n".join(over_limit))
