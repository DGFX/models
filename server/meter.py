import asyncio
import hashlib
from base64 import b64encode
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from server.money import UNPAID_ANSWERS_PER_SECOND, next_midnight
from server.people import SESSION_COOKIE, person_of
from server.problem import Problem
from server.records import now
from server.traffic import Group, Traffic

BYTES_AROUND_AN_ANSWER = 1000
SENTENCES: dict[Group, str] = {
    "strangers": "Visitors have used up what this app can send them today. "
    "It opens again at midnight UTC.",
    "people": "This app has sent as much as it can today. "
    "It opens again at midnight UTC.",
}
CLOSED_PAGE = (Path(__file__).parent / "closed.html").read_text()
SCRIPT = CLOSED_PAGE.partition("<script>")[2].partition("</script>")[0]
SCRIPT_HASH = b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
CLOSED_PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        f"default-src 'none'; script-src 'sha256-{SCRIPT_HASH}'; connect-src 'self'; "
        "style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
}

traffic = Traffic()


class Meter:
    """Pays for every answer before it goes out, from the share of who asks."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.next_turn = 0.0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        token = request.cookies.get(SESSION_COOKIE)
        person = await run_in_threadpool(person_of, token)
        group: Group = "people" if person else "strangers"
        request.state.person = person
        request.state.group = group
        request.state.is_paid = False
        if not await traffic.pay(group, BYTES_AROUND_AN_ANSWER):
            await self.wait_for_a_turn()
            if request.url.path != "/api/sign-in":
                await closed(request)(scope, receive, send)
                return

        async def pay_and_send(message: Message) -> None:
            if message["type"] == "http.response.start" and not request.state.is_paid:
                headers = dict(message["headers"])
                await traffic.pay_what_is_left(
                    group, int(headers.get(b"content-length", 0))
                )
            await send(message)

        await self.app(scope, receive, pay_and_send)

    async def wait_for_a_turn(self) -> None:
        """Answers that no share pays for go out slowly, so that they stay cheap."""
        at = asyncio.get_running_loop().time()
        self.next_turn = max(at, self.next_turn) + 1 / UNPAID_ANSWERS_PER_SECOND
        await asyncio.sleep(self.next_turn - at)


async def pay_for_file(request: Request, size: int) -> None:
    if not await traffic.pay(request.state.group, size):
        raise used_up(request)
    request.state.is_paid = True


def used_up(request: Request) -> Problem:
    sentence = SENTENCES[request.state.group]
    return Problem(sentence, 429, opens_at=next_midnight(now()))


def closed(request: Request) -> Response:
    if request.url.path.startswith("/api/"):
        return refusal(used_up(request))
    page = CLOSED_PAGE.replace("{sentence}", SENTENCES[request.state.group])
    return HTMLResponse(page, 429, CLOSED_PAGE_HEADERS)


def refusal(problem: Problem) -> JSONResponse:
    answer = {"error": problem.sentence}
    if problem.opens_at:
        answer["opens_at"] = f"{problem.opens_at:%Y-%m-%dT%H:%M:%SZ}"
    return JSONResponse(answer, problem.status, {"Cache-Control": "no-store"})
