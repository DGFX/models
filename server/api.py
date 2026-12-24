import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import Cookie, Depends, FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from server import files, jobs
from server.awake import count_time_awake
from server.money import spending
from server.pages import read_pages
from server.people import (
    DEVICE_LINK_LIFETIME,
    SESSION_LIFETIME,
    new_link_token,
    person_of,
    sign_in,
    sign_out,
)
from server.problem import Problem
from server.records import records, runs, uploads

SESSION_COOKIE = "__Host-session"
MOST_JSON_BYTES = 100_000
CONTENT_POLICY = "; ".join(
    [
        "default-src 'self'",
        "worker-src 'self' blob:",
        "connect-src 'self' blob: data:",
        "img-src 'self' blob: data:",
        "style-src 'self' 'unsafe-inline'",
        *("object-src 'none'", "base-uri 'none'", "form-action 'self'"),
        "frame-ancestors 'none'",
    ]
)
PAGES = read_pages()
MOST_SPLATS = max(page.input.max_splats for page in PAGES.values() if page.input)

api = FastAPI(
    docs_url=None, redoc_url=None, openapi_url=None, lifespan=count_time_awake
)
one_part_at_a_time = defaultdict[str, asyncio.Lock](asyncio.Lock)

SessionToken = Annotated[str | None, Cookie(alias=SESSION_COOKIE)]


def visitor(session_token: SessionToken = None) -> str | None:
    return person_of(session_token)


Visitor = Annotated[str | None, Depends(visitor)]


def signed_in_person(person: Visitor) -> str:
    if person is None:
        raise Problem("Please sign in on this device first.", 401)
    return person


Person = Annotated[str, Depends(signed_in_person)]


class SignIn(BaseModel):
    token: str


class NewFile(BaseModel):
    name: str
    bytes: int


def refusal(problem: Problem) -> JSONResponse:
    answer = {"error": problem.sentence}
    if problem.opens_at:
        answer["opens_at"] = iso(problem.opens_at)
    return JSONResponse(answer, problem.status)


def iso(at: datetime | None) -> str | None:
    return f"{at:%Y-%m-%dT%H:%M:%SZ}" if at else None


def with_iso_times(job: dict) -> dict:
    return jobs.public(job) | {
        "started_at": iso(job["started_at"]),
        "deleted_at": iso(job["deleted_at"]),
    }


def problem_of(request: Request) -> Problem | None:
    if request.method in ("GET", "HEAD"):
        return None
    origin = request.headers.get("origin")
    if origin not in (
        None,
        f"https://{request.headers.get('host')}",
    ) or request.headers.get("sec-fetch-site", "none") in ("same-site", "cross-site"):
        return Problem("This request came from another page, so it is refused.", 403)
    is_chunked = "transfer-encoding" in request.headers
    size = int(request.headers.get("content-length", 0))
    if request.method == "POST" and (is_chunked or size > MOST_JSON_BYTES):
        return Problem("This request is too big.", 413)
    return None


@api.middleware("http")
async def guard(
    request: Request, answer: Callable[[Request], Awaitable[Response]]
) -> Response:
    problem = problem_of(request)
    response = refusal(problem) if problem else await answer(request)
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = CONTENT_POLICY
    return response


@api.exception_handler(Problem)
def tell_problem(_: Request, problem: Problem) -> JSONResponse:
    return refusal(problem)


@api.exception_handler(RequestValidationError)
def tell_wrong_form(_: Request, __: RequestValidationError) -> JSONResponse:
    return refusal(Problem("This request does not have the right form."))


@api.exception_handler(HTTPException)
def tell_wrong_address(_: Request, error: HTTPException) -> JSONResponse:
    return refusal(Problem("There is nothing at this address.", error.status_code))


@api.exception_handler(Exception)
def tell_failure(_: Request, __: Exception) -> JSONResponse:
    return refusal(Problem("The server had a problem. Try again in a minute.", 500))


@api.post("/api/sign-in")
def post_sign_in(body: SignIn, response: Response) -> dict:
    response.set_cookie(
        SESSION_COOKIE,
        sign_in(body.token),
        max_age=int(SESSION_LIFETIME.total_seconds()),
        secure=True,
        httponly=True,
        samesite="strict",
    )
    return {"signed_in": True}


@api.post("/api/sign-out")
def post_sign_out(response: Response, session_token: SessionToken = None) -> dict:
    if session_token:
        sign_out(session_token)
    response.delete_cookie(
        SESSION_COOKIE, secure=True, httponly=True, samesite="strict"
    )
    return {"signed_in": False}


@api.post("/api/device-links")
def post_device_link(request: Request, person: Person) -> dict:
    token, expires_at = new_link_token(person, DEVICE_LINK_LIFETIME)
    return {
        "url": f"https://{request.headers['host']}/sign-in#{token}",
        "expires_at": iso(expires_at),
    }


@api.get("/api/status")
def get_status(person: Visitor) -> dict:
    jobs.settle_open_jobs()
    status = spending()
    return {
        "signed_in": person is not None,
        **status,
        "opens_at": iso(status["opens_at"]),
    }


@api.get("/api/models")
def get_models() -> list[dict]:
    listed = []
    for page in PAGES.values():
        samples = []
        for written in page.as_written.get("samples", []):
            published = records.get(jobs.sample_key(page.id, written["id"]))
            job = published and with_iso_times(jobs.job_of(None, published["job"]))
            samples.append(written | {"job": job})
        listed.append(page.as_written | {"id": page.id, "samples": samples})
    return listed


@api.post("/api/files")
def post_file(body: NewFile, person: Person) -> dict:
    file = files.announce(person, body.name, body.bytes, PAGES.values())
    return {"id": file["id"], "received": 0}


@api.put("/api/files/{file_id}")
async def put_file(file_id: str, offset: int, request: Request, person: Person) -> dict:
    await run_in_threadpool(files.file_of, person, file_id)
    async with one_part_at_a_time[file_id]:
        file = await run_in_threadpool(files.file_of, person, file_id)
        if file["splats"] is None:
            file["received"] = await files.receive(file, offset, request.stream())
            if file["received"] == file["bytes"]:
                await uploads.commit.aio()
                try:
                    file["splats"] = await run_in_threadpool(
                        files.check, file, MOST_SPLATS
                    )
                except Problem:
                    await run_in_threadpool(files.drop, file)
                    raise
            await records.put.aio(f"file:{file_id}", file)
    if file["splats"] is None:
        return {"received": file["received"]}
    return {"received": file["received"], "splats": file["splats"]}


@api.post("/api/forecast")
def post_forecast(body: jobs.JobRequest, person: Person) -> dict:
    planned = jobs.plan(person, body, PAGES)
    return {"usd": round(planned.usd, 6), "seconds": planned.seconds}


@api.post("/api/jobs")
def post_job(body: jobs.JobRequest, person: Person) -> dict:
    return with_iso_times(jobs.start(person, jobs.plan(person, body, PAGES)))


@api.get("/api/jobs")
def get_jobs(person: Person, model: str | None = None) -> list[dict]:
    return [with_iso_times(job) for job in jobs.jobs_of(person, model)]


@api.get("/api/jobs/{job_id}")
def get_job(job_id: str, person: Visitor) -> dict:
    return with_iso_times(jobs.job_of(person, job_id))


def stored_file(request: Request, job: dict, stored_as: str) -> Response:
    headers = {"ETag": f'"{stored_as}"', "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    return StreamingResponse(
        runs.read_file(f"{job['id']}/{stored_as}"),
        media_type="application/octet-stream",
        headers=headers,
    )


@api.get("/api/jobs/{job_id}/input-view")
def get_input_view(job_id: str, request: Request, person: Visitor) -> Response:
    job = jobs.job_of(person, job_id)
    if not job["has_input_view"]:
        raise Problem(jobs.NO_SUCH_JOB, 404)
    return stored_file(request, job, "input-view")


@api.get("/api/jobs/{job_id}/result-view")
def get_result_view(job_id: str, request: Request, person: Visitor) -> Response:
    job = jobs.job_of(person, job_id)
    if job["result"] is None:
        raise Problem(jobs.NO_SUCH_JOB, 404)
    return stored_file(request, job, "result-view")


@api.get("/api/jobs/{job_id}/result")
def get_result(job_id: str, request: Request, person: Visitor) -> Response:
    job = jobs.job_of(person, job_id)
    result = job["result"]
    if result is None:
        raise Problem(jobs.NO_SUCH_JOB, 404)
    response = stored_file(request, job, result["stored_as"])
    response.headers["Content-Disposition"] = (
        f"attachment; filename*=UTF-8''{quote(result['name'], safe='')}"
    )
    if response.status_code == 200:
        response.headers["Content-Length"] = str(result["bytes"])
    return response


def add_web_pages(dist: Path) -> None:
    built = {str(it.relative_to(dist)): it for it in dist.rglob("*") if it.is_file()}

    @api.get("/{path:path}")
    def get_web_page(path: str) -> Response:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404)
        is_hashed = path.startswith("assets/")
        return FileResponse(
            built.get(path, dist / "index.html"),
            headers={
                "Cache-Control": "public, max-age=31536000, immutable"
                if is_hashed and path in built
                else "no-cache"
            },
        )
