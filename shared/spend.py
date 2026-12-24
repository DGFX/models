import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import modal
from modal.workspace import Workspace

from shared.gpu_runs import MAX_MONTH_USD, write_actual_costs

PROJECT = "dgfx-models"


class BudgetError(Exception):
    pass


@dataclass(frozen=True)
class Reservation:
    work: str
    gpu: str
    started: datetime
    hourly_usd: Decimal
    usd: Decimal
    ended: datetime | None = None

    def closed(self) -> "Reservation":
        now = datetime.now(UTC)
        hours = Decimal((now - self.started).total_seconds()) / 3600
        return replace(self, ended=now, usd=min(self.usd, self.hourly_usd * hours))

    def is_settled(self, billed_usd: Decimal) -> bool:
        if self.ended is None:
            return False
        now = datetime.now(UTC)
        is_on_last_bill = (self.ended.year, self.ended.month) != (now.year, now.month)
        waited = now - self.ended
        return is_on_last_bill or waited > timedelta(hours=3 if billed_usd else 24)


def open_ledger(name: str = f"{PROJECT}-ledger") -> modal.Dict:
    return modal.Dict.from_name(name, create_if_missing=True)


def read_bill() -> Mapping[str, Decimal]:
    billing = Workspace.from_context().billing
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    month = today.replace(day=1)
    recent = max(month, today - timedelta(days=2))
    rows = [*billing.report(start=recent, resolution="h", tag_names=["*"])]
    if recent > month:
        rows += billing.report(start=month, end=recent, resolution="d", tag_names=["*"])
    billed = defaultdict[str, Decimal](Decimal)
    for row in rows:
        if row.tags.get("project") == PROJECT or row.description.startswith(PROJECT):
            billed[row.description] += row.cost
    return billed


def not_billed_yet(
    ledger: modal.Dict, billed: Mapping[str, Decimal]
) -> dict[str, Decimal]:
    return {
        run: max(reservation.usd - billed.get(run, Decimal(0)), Decimal(0))
        for run, reservation in ledger.items()
    }


def reserve(
    ledger: modal.Dict,
    run: str,
    reservation: Reservation,
    billed: Mapping[str, Decimal],
) -> Decimal:
    ledger.put(run, reservation)
    reserved = not_billed_yet(ledger, billed)
    others_usd = sum([*billed.values(), *reserved.values()], -reserved[run])
    if others_usd + reservation.usd > MAX_MONTH_USD:
        ledger.pop(run)
        raise BudgetError(
            f"{others_usd:.2f} USD of this month are spent or reserved. With up to "
            f"{reservation.usd:.2f} USD for this run it could pass {MAX_MONTH_USD} "
            "USD. `uv run modal-spend` shows what is reserved."
        )
    return others_usd


def running_apps() -> list[dict[str, str]]:
    listing = subprocess.run(
        [sys.executable, "-m", "modal", "app", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        app
        for app in json.loads(listing.stdout)
        if app["description"].startswith(PROJECT) and app["state"] != "stopped"
    ]


def settle(ledger: modal.Dict, billed: Mapping[str, Decimal]) -> None:
    unfinished = {}
    for run, reservation in list(ledger.items()):
        if reservation.is_settled(billed.get(run, Decimal(0))):
            ledger.pop(run, None)
        elif reservation.ended is None:
            unfinished[run] = reservation
    started_before = datetime.now(UTC) - timedelta(minutes=10)
    if any(reservation.started < started_before for reservation in unfinished.values()):
        running = {app["description"] for app in running_apps()}
        for run, reservation in unfinished.items():
            if reservation.started < started_before and run not in running:
                ledger.put(run, reservation.closed())


def main() -> None:
    billed = read_bill()
    ledger = open_ledger()
    settle(ledger, billed)
    reserved = not_billed_yet(ledger, billed)
    write_actual_costs({run: usd for run, usd in billed.items() if run not in reserved})

    billed_usd = sum(billed.values())
    reserved_usd = sum(reserved.values())
    print(
        f"{datetime.now(UTC):%B %Y}: {billed_usd:.4f} USD billed, "
        f"{reserved_usd:.4f} USD reserved, together "
        f"{billed_usd + reserved_usd:.2f} of {MAX_MONTH_USD} USD"
    )
    print("\nRuns that Modal has not billed in full yet:")
    for run, reservation in ledger.items():
        end = f"ended {reservation.ended:%H:%M} UTC" if reservation.ended else "open"
        print(
            f"  {run}: {reservation.work}, {reservation.gpu}, "
            f"started {reservation.started:%d %b %H:%M} UTC, {end}, "
            f"{reservation.usd:.4f} USD"
        )
    print("\nOur apps that exist on Modal right now:")
    for app in running_apps():
        print(
            f"  {app['description']}: {app['state']}, {app['tasks']} containers, "
            f"since {app['created_at']}"
        )
