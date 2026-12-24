import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path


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
    with Path("gpu_runs.csv").open(newline="") as log:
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


def main() -> None:
    gpu_runs = read_gpu_runs()
    usd_by_month = defaultdict[str, Decimal](Decimal)
    usd_by_work = defaultdict[str, Decimal](Decimal)
    for gpu_run in gpu_runs:
        usd_by_month[gpu_run.month] += gpu_run.cost_usd
        usd_by_work[gpu_run.work] += gpu_run.cost_usd

    for month, usd in usd_by_month.items():
        print(f"{month}: {usd} of 50 USD")
    for work, usd in usd_by_work.items():
        print(f"{work}: {usd} USD")
    print(f"total: {sum(usd_by_work.values())} USD")

    over_limit = []
    for gpu_run in gpu_runs:
        if gpu_run.actual_usd is not None:
            continue
        label = f"{gpu_run.started} {gpu_run.work}"
        if gpu_run.estimate_usd > 10:
            over_limit.append(
                f"{label}: {gpu_run.estimate_usd} USD is over 10 USD for one run"
            )
        if usd_by_month[gpu_run.month] > 50:
            over_limit.append(f"{label}: this run brings {gpu_run.month} over 50 USD")
    if over_limit:
        sys.exit("\n".join(over_limit))
