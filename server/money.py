from datetime import datetime, time, timedelta
from typing import TypedDict

from server.problem import Problem
from server.records import now, one_at_a_time, records

DAY_LIMIT_USD = 2.0
CPU_CORE_SECOND_USD = 0.0000131
MEMORY_GIB_SECOND_USD = 0.00000222
WEB_CORES = 0.5
WEB_GIB = 0.5
CHECK_CORES = 2
CHECK_GIB = 4
CHECK_TIMEOUT = 90
GRACE_SECONDS = 30


TRAFFIC_GIB_USD = 0.04
SHARE_OF_TRAFFIC_USD = {"strangers": 0.25, "people": 0.35}
UNPAID_ANSWERS_PER_SECOND = 5
UNPAID_ANSWERS_USD = 0.04


class Expense(TypedDict):
    day: str
    usd: float
    is_reserved: bool


def usd_per_second(cores: float, gib: float) -> float:
    return cores * CPU_CORE_SECOND_USD + gib * MEMORY_GIB_SECOND_USD


CHECK_USD_PER_SECOND = usd_per_second(CHECK_CORES, CHECK_GIB)
DEAREST_CHECK_USD = (CHECK_TIMEOUT + GRACE_SECONDS) * CHECK_USD_PER_SECOND


def ledger_key(day: datetime) -> str:
    return f"spend:{day:%Y-%m}"


def reserve(expense_id: str, today: datetime, usd: float) -> None:
    """Call it while holding one_at_a_time."""
    ledger: dict[str, Expense] = records.get(ledger_key(today), {})
    if usd > left_today(ledger, today):
        raise Problem(
            "The money for today is used up. The app opens again at midnight UTC.",
            429,
            opens_at=next_midnight(today),
        )
    ledger[expense_id] = {"day": f"{today:%Y-%m-%d}", "usd": usd, "is_reserved": True}
    records[ledger_key(today)] = ledger


def write_expense(expense_id: str, reserved_at: datetime, usd: float) -> None:
    """Call it while holding one_at_a_time."""
    ledger: dict[str, Expense] = records.get(ledger_key(reserved_at), {})
    day = f"{reserved_at:%Y-%m-%d}"
    ledger[expense_id] = {"day": day, "usd": usd, "is_reserved": False}
    records[ledger_key(reserved_at)] = ledger


def settle(expense_id: str, reserved_at: datetime, usd: float) -> None:
    with one_at_a_time():
        write_expense(expense_id, reserved_at, usd)


def held_today(ledger: dict[str, Expense], today: datetime) -> float:
    return sum(
        expense["usd"]
        for expense in ledger.values()
        if expense["day"] == f"{today:%Y-%m-%d}"
    )


def left_today(ledger: dict[str, Expense], today: datetime) -> float:
    until_midnight = (next_midnight(today) - today).total_seconds()
    web_until_midnight = until_midnight * usd_per_second(WEB_CORES, WEB_GIB)
    traffic = sum(SHARE_OF_TRAFFIC_USD.values()) + UNPAID_ANSWERS_USD
    return DAY_LIMIT_USD - held_today(ledger, today) - web_until_midnight - traffic


def next_midnight(today: datetime) -> datetime:
    return datetime.combine(today + timedelta(days=1), time(), today.tzinfo)


def spending() -> dict:
    today = now()
    ledger: dict[str, Expense] = records.get(ledger_key(today), {})
    paid = {
        expense_id: expense
        for expense_id, expense in ledger.items()
        if not expense["is_reserved"]
    }
    is_used_up = left_today(ledger, today) < DEAREST_CHECK_USD
    return {
        "month_usd": round(sum(expense["usd"] for expense in paid.values()), 6),
        "today_usd": round(held_today(paid, today), 6),
        "day_limit_usd": DAY_LIMIT_USD,
        "opens_at": next_midnight(today) if is_used_up else None,
    }
