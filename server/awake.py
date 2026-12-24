import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

from server.meter import traffic
from server.money import WEB_CORES, WEB_GIB, settle, usd_per_second
from server.records import now
from shared.app_jobs import billed_seconds

SECONDS_BETWEEN_PAYMENTS = 60
CONTAINER = uuid4().hex[:8]


def pay_time_awake() -> None:
    at = now()
    since_midnight = (
        at - at.replace(hour=0, minute=0, second=0, microsecond=0)
    ).total_seconds()
    seconds = min(billed_seconds(), since_midnight)
    settle(f"web-{CONTAINER}-{at:%d}", at, seconds * usd_per_second(WEB_CORES, WEB_GIB))


async def pay_every_minute() -> None:
    while True:
        await run_in_threadpool(pay_time_awake)
        await asyncio.sleep(SECONDS_BETWEEN_PAYMENTS)


@asynccontextmanager
async def count_time_awake(_: FastAPI) -> AsyncGenerator[None]:
    paying = asyncio.create_task(pay_every_minute())
    yield
    paying.cancel()
    await traffic.give_back()
    await run_in_threadpool(pay_time_awake)
