import asyncio
from collections import defaultdict
from typing import Literal

from fastapi.concurrency import run_in_threadpool

from server.money import SHARE_OF_TRAFFIC_USD, TRAFFIC_GIB_USD
from server.records import now, one_at_a_time, records

type Group = Literal["strangers", "people"]

TAKEN_AT_ONCE = 8 << 20
SHARE_BYTES = {
    group: int(usd / TRAFFIC_GIB_USD * (1 << 30))
    for group, usd in SHARE_OF_TRAFFIC_USD.items()
}


def take(day: str, group: Group, size: int) -> int:
    """Notes the bytes before they are sent, so a restart cannot send them twice."""
    key = f"traffic:{day}"
    with one_at_a_time():
        taken = records.get(key, {})
        before = taken.get(group, 0)
        granted = min(size, SHARE_BYTES[group] - before)
        records[key] = taken | {group: before + granted}
    return granted


class Traffic:
    """The bytes that this server has taken from the shares of today."""

    def __init__(self) -> None:
        self.day = ""
        self.left = defaultdict[Group, int](int)
        self.used_up = set[Group]()
        self.lock = asyncio.Lock()

    async def pay(self, group: Group, size: int) -> bool:
        async with self.lock:
            today = f"{now():%Y-%m-%d}"
            if self.day != today:
                self.day = today
                self.left.clear()
                self.used_up.clear()
            missing = size - self.left[group]
            if missing > 0 and group not in self.used_up:
                asked = max(missing, TAKEN_AT_ONCE)
                granted = await run_in_threadpool(take, today, group, asked)
                self.left[group] += granted
                if granted < asked:
                    self.used_up.add(group)
            if self.left[group] < size:
                return False
            self.left[group] -= size
            return True

    async def pay_what_is_left(self, group: Group, size: int) -> None:
        if not await self.pay(group, size):
            self.left[group] = 0

    async def give_back(self) -> None:
        async with self.lock:
            for group, left in self.left.items():
                await run_in_threadpool(take, self.day, group, -left)
            self.left.clear()
