from collections.abc import Callable
from pathlib import Path

import modal

from server.money import (
    CHECK_CORES,
    CHECK_GIB,
    CHECK_TIMEOUT,
    GRACE_SECONDS,
    WEB_CORES,
    WEB_GIB,
)
from server.records import APP, UPLOADS, uploads
from shared.splat_tools.image import SPLAT_TOOLS, splat_image, with_scripts

REPO = Path(__file__).parents[1]
DIST = "/root/dist"

app = modal.App(
    APP,
    tags={"project": "dgfx-models", "model": "test_app"},
    include_source=False,
)

server_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi==0.168.4")
    .add_local_python_source("server", "shared")
)
web_image = (
    server_image.add_local_dir(
        REPO / "models", "/root/models", ignore=["**/*", "!*/page.json"]
    )
    .add_local_dir(REPO / "web/dist", DIST)
    .add_local_file(REPO / "server/closed.html", "/root/server/closed.html")
)
checker_image = with_scripts(splat_image, "shared/splat_tools").add_local_python_source(
    "server", "shared"
)
sample_image = with_scripts(
    splat_image.apt_install("ca-certificates"), "shared/splat_tools"
).add_local_python_source("server", "shared")


@app.function(
    image=web_image,
    volumes={str(UPLOADS): uploads},
    cpu=(WEB_CORES, WEB_CORES),
    memory=(int(WEB_GIB * 1024), int(WEB_GIB * 1024)),
    timeout=3600,
    max_containers=1,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web() -> Callable:
    from server.api import add_web_pages, api

    add_web_pages(Path(DIST))
    return api


@app.function(
    image=checker_image,
    cpu=(CHECK_CORES, CHECK_CORES),
    memory=(CHECK_GIB * 1024, CHECK_GIB * 1024),
    timeout=CHECK_TIMEOUT + GRACE_SECONDS,
    max_containers=5,
    scaledown_window=2,
    restrict_modal_access=True,
    block_network=True,
    single_use_containers=True,
    allow_pickle=False,
)
def check_splats(stored_as: str, most_splats: int) -> dict:
    import json

    from shared.app_jobs import JobFailed, billed_seconds, run_locked

    script = f"{SPLAT_TOOLS}/shared/splat_tools/check.mjs"
    try:
        said = run_locked(
            ["node", script, f"/input/{stored_as}", str(most_splats)],
            "This file could not be read. Please try another one.",
            CHECK_TIMEOUT - billed_seconds(),
        )
        answer = json.loads(said.splitlines()[-1])
    except JobFailed as failure:
        answer = {"error": str(failure)}
    return answer | {"seconds": billed_seconds()}


@app.function(
    image=sample_image,
    cpu=(CHECK_CORES, CHECK_CORES),
    memory=(CHECK_GIB * 1024, CHECK_GIB * 1024),
    timeout=300,
    scaledown_window=2,
    volumes={str(UPLOADS): uploads},
)
def make_sample(
    file_id: str, script: str | None, download: dict | None
) -> tuple[int, float]:
    import subprocess

    from server.sample_files import fetch
    from shared.app_jobs import billed_seconds

    target = UPLOADS / file_id / "input.ply"
    target.parent.mkdir()
    if download:
        fetch(download["url"], download["sha256"], target)
    else:
        subprocess.run(["node", f"{SPLAT_TOOLS}/{script}", str(target)], check=True)
    uploads.commit()
    return target.stat().st_size, billed_seconds()


@app.function(
    image=web_image,
    schedule=modal.Period(days=1),
    cpu=(WEB_CORES, WEB_CORES),
    memory=(int(WEB_GIB * 1024), int(WEB_GIB * 1024)),
    timeout=600,
    scaledown_window=2,
)
def clean_up(on: str = "") -> list[str]:
    from datetime import UTC, datetime

    from server.awake import pay_time_awake
    from server.cleanup import delete_old_things
    from server.records import now

    at = datetime.fromisoformat(on).replace(tzinfo=UTC) if on else now()
    deleted = delete_old_things(at)
    pay_time_awake()
    print(f"deleted {len(deleted)} things")
    return deleted
