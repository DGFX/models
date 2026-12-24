from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO
from itertools import combinations, product
from pathlib import Path

import modal
import numpy as np

from shared.cameras import Camera
from shared.checks import Checks
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.splats import (
    FLAT_WAVE,
    Splat,
    SplatFileError,
    build_splat,
    read_ply,
    write_ply,
)

SAMPLES = (
    "https://raw.githubusercontent.com/nianticlabs/spz/"
    "467602e5fb483717f1b83a7cc3b63a11d1f1b6ab/samples"
)
SHEET = Path(__file__).with_name("renderer-check.webp")

app = modal.App()
image = (
    gpu_image.apt_install("curl", "libatomic1", "libvulkan1", "mesa-vulkan-drivers")
    .run_commands(
        "curl -fsSL https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.gz "
        "| tar -xz -C /usr/local --strip-components=1",
        "npm install --global --ignore-scripts @playcanvas/splat-transform@3.13.1",
        "npm install --prefix /viewer --ignore-scripts "
        "three@0.187.0 @sparkjsdev/radix@0.0.2",
    )
    .uv_pip_install("playwright==1.66.1")
    .run_commands("playwright install --with-deps --only-shell chromium")
    .add_local_file(Path(__file__).with_name("web_viewer.html"), "/viewer/index.html")
    .add_local_python_source("shared")
)
with image.imports():
    import torch
    from PIL import Image
    from playwright.sync_api import Route, sync_playwright
    from torch.nn.functional import pad

    from shared.renderer import (
        DRAWINGS,
        Rendering,
        SplatTensors,
        render,
        render_colour,
        render_features,
        seen_colours,
        to_tensors,
        world_to_camera,
    )


def look_at(
    name: str, eye: Sequence[float], target: Sequence[float], size: int
) -> Camera:
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 1, 0))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    to_camera = np.eye(4)
    to_camera[:3, :3], to_camera[:3, 3] = rotation, -rotation @ eye
    width, height = 4 * size, 3 * size
    focal = 1.2 * height
    return Camera(
        name, width, height, (focal, focal), (width / 2, height / 2), to_camera
    )


def known_alpha(
    drawing: str, opacity: float, variance: float, distance: float
) -> float:
    blur = 0.1 if drawing == "antialiased" else 0.3
    keeps_light = drawing in ("classic", "converter")
    blurred = variance + blur
    peak = opacity * (1 if keeps_light else variance / blurred)
    rim = math.exp(-4.5) if drawing == "converter" else 0
    return peak * (math.exp(-(distance**2) / blurred / 2) - rim)


def check_by_hand(checks: Checks) -> None:
    far, near = 1, 2
    colours = np.array([[1, 1, 1], [0.2, 0.4, 0.9], [0.8, 0.5, 0.1]])
    positions = np.array([[0, 0, np.nan], [0, 0, 4], [0, 0, 2]])
    splat = build_splat(
        positions,
        np.full((3, 3), math.log(0.08)),
        np.tile([1.0, 0, 0, 0], (3, 1)),
        np.array([0, 0, math.log(0.6 / 0.4)]),
        ((colours - 0.5) / FLAT_WAVE)[:, None],
    )
    camera = Camera("", 61, 45, (50.0, 50.0), (30.5, 20.5), np.eye(4))
    away = replace(camera, world_to_camera=np.diag([-1.0, 1, -1, 1]))
    background = np.array([0.3, 0.6, 0.2])
    turned = math.radians(40)
    flat = build_splat(
        positions[[near]],
        np.log([[0.2, 0.2, 0.001]]),
        np.array([[math.cos(turned / 2), math.sin(turned / 2), 0, 0]]),
        np.array([3.0]),
        np.zeros((1, 1, 3)),
    )
    for drawing in DRAWINGS:
        view = render(
            to_tensors(splat),
            camera,
            drawing,
            background.tolist(),
            features=torch.eye(3, device="cuda"),
            strongest=4,
        )
        for distance in (0, 3):
            front = known_alpha(drawing, 0.6, 4, distance)
            back = (1 - front) * known_alpha(drawing, 0.5, 1, distance)
            alpha = front + back
            known = [
                front * colours[near] + back * colours[far] + (1 - alpha) * background,
                [front, back, 0, 0],
                [0, back, front],
                [alpha, (2 * front + 4 * back) / alpha],
            ]
            seen = [
                view.colour,
                view.weights,
                view.features,
                view.alpha[..., None],
                view.depth[..., None],
            ]
            found = torch.cat(seen, dim=-1)[20, 30 + distance].cpu().numpy()
            rows = view.rows[20, 30 + distance].tolist()
            error = np.abs(found - np.concatenate(known)).max()
            checks.expect(
                error < 1e-4 and rows == [near, far, -1, -1],
                f"{drawing}: two splats behind each other, {distance} pixels from "
                "their centre, have the colour, alpha, depth, features, weights and "
                f"rows worked out by hand (largest error {error:.1e})",
            )
        normal = render(to_tensors(flat), camera, drawing).normals[20, 30].tolist()
        checks.expect(
            np.allclose(normal, (0, math.sin(turned), -math.cos(turned)), atol=1e-4),
            f"{drawing}: a flat splat turned by 40 degrees has the known normal",
        )
        empty = render(to_tensors(splat), away, drawing, strongest=1)
        checks.expect(
            not empty.alpha.any() and bool((empty.rows == -1).all()),
            f"{drawing}: a camera that looks away sees nothing",
        )
    for note, drawing in ((None, "classic"), ("antialiased", "antialiased")):
        noted = splat if note is None else splat.with_drawing(note)
        checks.expect(
            render(to_tensors(noted), camera).drawing == drawing,
            f"as trained means {drawing} when the file notes {note}",
        )
    try:
        to_tensors(splat.with_drawing("unheard-of"))
        refusal = ""
    except SplatFileError as error:
        refusal = str(error)
    checks.expect(bool(refusal), f"an unknown setting is refused: {refusal}")


def made_up_splat(count: int) -> Splat:
    random = np.random.default_rng(3)
    return build_splat(
        random.uniform([-2, -1.5, -0.5], [2, 1.5, 6], (count, 3)),
        random.uniform(math.log(0.004), math.log(0.25), (count, 3)),
        random.normal(size=(count, 4)),
        random.normal(0, 2, count),
        random.normal(0, 0.15, (count, 16, 3)) * ([[4]] + 15 * [[1]]),
    )


def viewpoint(camera: Camera) -> dict[str, np.ndarray]:
    _, down, forward = camera.world_to_camera[:3, :3]
    position = camera.position
    return {"position": position, "target": position + forward, "up": -down}


def angle_of_view(camera: Camera) -> float:
    return math.degrees(2 * math.atan(camera.height / 2 / camera.focal[1]))


def draw_with_converter(file: Path, cameras: list[Camera]) -> list[np.ndarray]:
    frames = [
        {name: (value * [-1, -1, 1]).tolist() for name, value in place.items()}
        | {"fov": angle_of_view(camera)}
        for camera in cameras
        for place in [viewpoint(camera)]
    ]
    track = file.with_suffix(".json")
    track.write_text(json.dumps({"frames": frames}))
    size = f"{cameras[0].width}x{cameras[0].height}"
    words = ["splat-transform", "--quiet", "--gpu", "0", file, "--camera-track", track]
    words += ["--resolution", size, "--background", "0,0,0,0"]
    subprocess.run([*words, file.with_suffix(".webp")], check=True, timeout=300)
    pictures = []
    for path in sorted(file.parent.glob(f"{file.stem}.*.webp")):
        picture = np.asarray(Image.open(path).convert("RGBA")) / 255
        picture[..., :3] *= picture[..., 3:]
        pictures.append(picture)
    return pictures


def draw_with_web_viewer(file: Path, cameras: list[Camera]) -> list[np.ndarray]:
    views = [
        {name: value.tolist() for name, value in viewpoint(camera).items()}
        | {"width": camera.width, "height": camera.height, "fov": angle_of_view(camera)}
        for camera in cameras
    ]

    def answer(route: Route) -> None:
        path = route.request.url.removeprefix("http://viewer/")
        route.fulfill(path=file if path == file.name else Path("/viewer", path))

    with sync_playwright() as play:
        browser = play.chromium.launch(
            args=[
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
            ]
        )
        page = browser.new_page()
        page.route("**/*", answer)
        page.goto("http://viewer/index.html")
        pictures = page.evaluate(
            "work => window.drawSplat(work)", {"url": f"/{file.name}", "views": views}
        )
    shape = (cameras[0].height, cameras[0].width, 4)
    return [np.reshape(picture, shape)[::-1] / 255 for picture in pictures]


def pixels(view: Rendering) -> np.ndarray:
    whole = torch.cat([view.colour, view.alpha[..., None]], dim=-1)
    return whole.clamp(0, 1).cpu().numpy()


def psnr(ours: np.ndarray, theirs: np.ndarray) -> float:
    return -10 * math.log10(max(np.square(ours - theirs).mean(), 1e-10))


def fetch_scan(name: str, folder: Path) -> tuple[Path, dict[str, Path]]:
    packed, whole = folder / f"{name}.spz", folder / f"{name}.ply"
    merged, for_viewer = folder / f"{name}-merged.ply", folder / f"{name}-viewer.ply"
    with urllib.request.urlopen(f"{SAMPLES}/{name}.spz", timeout=120) as answer:
        packed.write_bytes(answer.read())
    for words in (
        [packed, whole],
        [packed, "--decimate", "10000", merged],
        [merged, "--ply-logit-opacity", for_viewer],
    ):
        subprocess.run(
            ["splat-transform", "--quiet", "--gpu", "cpu", *words],
            check=True,
            timeout=300,
        )
    return whole, {"converter": merged, "web-viewer": for_viewer}


def check_against_programs(
    checks: Checks, name: str, files: dict[str, Path], cameras: list[Camera]
) -> list[np.ndarray]:
    splat = to_tensors(read_ply(files["converter"]))
    strips = []
    for drawing, draw in (
        ("converter", draw_with_converter),
        ("web-viewer", draw_with_web_viewer),
    ):
        for camera, theirs in zip(cameras, draw(files[drawing], cameras), strict=True):
            ours = {
                setting: pixels(render(splat, camera, setting)) for setting in DRAWINGS
            }
            scores = {setting: psnr(ours[setting], theirs) for setting in DRAWINGS}
            others = max(
                score
                for setting, score in scores.items()
                if setting not in (drawing, "web-viewer-fast")
            )
            difference = np.abs(ours[drawing] - theirs)
            checks.expect(
                scores[drawing] > 45 and scores[drawing] > others + 6,
                f"{drawing}: {name}, {camera.name}, has {scores[drawing]:.1f} dB "
                f"against the picture of the program, the best other setting "
                f"{others:.1f} dB, and {(difference.max(axis=2) > 2 / 255).mean():.2%} "
                "of the pixels are more than 2 of 255 off",
            )
            if drawing == "web-viewer":
                fast = scores["web-viewer-fast"]
                checks.expect(
                    fast > max(40, others),
                    f"web-viewer-fast: {name}, {camera.name}, has {fast:.1f} dB "
                    "against the same picture",
                )
            strips.append(
                np.hstack([theirs, ours[drawing], (difference * 10).clip(0, 1)])
            )
    return strips


def check_rows(checks: Checks) -> None:
    count, strongest = 200, 8
    splat = to_tensors(made_up_splat(count))
    camera = look_at("", (0, 0, 0), (0, 0, 1), 64)
    for drawing in DRAWINGS:
        view = render(
            splat,
            camera,
            drawing,
            features=torch.eye(count, device="cuda"),
            strongest=strongest,
        )
        shares = pad(view.features, (0, 1)).gather(-1, view.rows % (count + 1))
        of_rows = (view.weights - shares).abs().max().item()
        heaviest = view.features.topk(strongest).values
        found = view.weights.sort(descending=True).values
        of_choice = (found - heaviest).abs().max().item()
        checks.expect(
            max(of_rows, of_choice) < 1e-3,
            f"{drawing}: the rows of every pixel are its {strongest} strongest of "
            f"{count} splats, with the share of each (largest errors {of_rows:.1e} "
            f"for a share, {of_choice:.1e} for the choice)",
        )
        marks = torch.zeros(count, 1, device="cuda", requires_grad=True)
        render(splat, camera, drawing, features=marks).features.sum().backward()
        filled = view.features.sum((0, 1))
        error = ((marks.grad[:, 0] - filled).abs().max() / filled.max()).item()
        checks.expect(
            error < 1e-4,
            f"{drawing}: one backward pass finds how much of the picture each of "
            f"the {count} splats fills (largest error {error:.1e} of the most)",
        )


def check_several_cameras(checks: Checks) -> None:
    splat = to_tensors(made_up_splat(3000))
    cameras = [
        look_at("", (x, y, 0), (0, 0, 3), 64) for x in (-1, 0, 1) for y in (0, 1)
    ]
    numbers = torch.rand(len(splat.positions), 11, device="cuda")
    for drawing in DRAWINGS:
        features, alphas = render_features(splat, cameras, numbers, drawing)
        views = [render(splat, camera, drawing, features=numbers) for camera in cameras]
        error = max(
            (features - torch.stack([view.features for view in views])).abs().max(),
            (alphas - torch.stack([view.alpha for view in views])).abs().max(),
        )
        checks.expect(
            error < 1e-4,
            f"{drawing}: own numbers and alpha from {len(cameras)} cameras in one call "
            f"are those of one call per camera (largest error {error:.1e})",
        )


def check_colours_alone(checks: Checks) -> None:
    splat = to_tensors(made_up_splat(3000))
    camera, background = look_at("", (0, 0, 0), (0, 0, 1), 64), (0.3, 0.6, 0.2)
    colours = seen_colours(splat, world_to_camera(splat, camera))
    below_zero = int((colours < 0).any(1).sum())
    for drawing in DRAWINGS:
        whole = render(splat, camera, drawing, background).colour
        alone = render_colour(splat, camera, drawing, background)
        error = (whole - alone).abs().max().item()
        checks.expect(
            below_zero > 0 and error < 1e-5,
            f"{drawing}: render_colour draws the colours of render, with {below_zero} "
            f"splats that have a colour below zero (largest error {error:.1e})",
        )


def check_picked_rows(checks: Checks) -> None:
    rows = np.random.default_rng(4).permutation(3000)[:1000]
    whole = made_up_splat(3000)
    few = replace(whole, table=whole.table[rows])
    camera = look_at("", (0, 0, 0), (0, 0, 1), 64)
    picked = to_tensors(whole).pick(torch.from_numpy(rows).cuda())
    pictures = [render(splat, camera).colour for splat in (picked, to_tensors(few))]
    checks.expect(
        torch.equal(*pictures),
        "picked splats draw the same picture as a file that holds only them",
    )


def check_recovery(checks: Checks) -> None:
    truth = to_tensors(made_up_splat(300))
    cameras = [look_at("", (x, y, -4), (0, 0, 3), 40) for x in (-3, 3) for y in (-1, 1)]
    for drawing in DRAWINGS:
        with torch.no_grad():
            targets = [render(truth, camera, drawing).colour for camera in cameras]
        torch.manual_seed(5)
        values = [
            truth.positions,
            truth.sizes.log(),
            truth.rotations,
            truth.opacities.logit(),
            truth.harmonics,
        ]
        amounts = (0.03, 0.2, 0.1, 0.5, 0.1)
        values = [
            (value + amount * torch.randn_like(value)).requires_grad_()
            for value, amount in zip(values, amounts, strict=True)
        ]
        optimiser = torch.optim.Adam(values, lr=0.01)
        errors = []
        for _ in range(400):
            positions, log_sizes, rotations, logits, harmonics = values
            guess = SplatTensors(
                positions, log_sizes.exp(), rotations, logits.sigmoid(), harmonics
            )
            error = torch.stack(
                [
                    (render(guess, camera, drawing).colour - target).square().mean()
                    for camera, target in zip(cameras, targets, strict=True)
                ]
            ).mean()
            optimiser.zero_grad()
            error.backward()
            optimiser.step()
            errors.append(error.item())
        before, after = (-10 * math.log10(errors[step]) for step in (0, -1))
        checks.expect(
            after > before + 15,
            f"{drawing}: training brings 300 disturbed splats back "
            f"from {before:.1f} to {after:.1f} dB in 400 steps",
        )


def measure_distances(name: str, splat: SplatTensors, cameras: list[Camera]) -> None:
    pairs = list(combinations(DRAWINGS, 2))
    print(f"| {name} | " + " | ".join(f"{a}, {b}" for a, b in pairs) + " |")
    print("|---" * (len(pairs) + 1) + "|")
    for camera in cameras:
        views = {
            drawing: pixels(render(splat, camera, drawing)) for drawing in DRAWINGS
        }
        scores = [f"{psnr(views[a], views[b]):.1f}" for a, b in pairs]
        print(f"| {camera.name} | " + " | ".join(scores) + " |", flush=True)


def measure_speed(splat: SplatTensors, camera: Camera) -> None:
    print(
        "| Setting | Call | Draw (ms) | Draw and train (ms) | Memory (GB) |\n"
        "|---|---|---|---|---|"
    )
    for drawing, draw in product(DRAWINGS, (render, render_colour)):
        harmonics = splat.harmonics.clone().requires_grad_()
        positions = splat.positions.clone().requires_grad_()
        trained = replace(splat, harmonics=harmonics, positions=positions)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            view = draw(trained, camera, drawing)
            torch.cuda.synchronize()
            drawn = time.perf_counter()
            colour = view.colour if isinstance(view, Rendering) else view
            colour.square().mean().backward()
            torch.cuda.synchronize()
            trained_at = time.perf_counter()
        print(
            f"| {drawing} | {draw.__name__} | {1000 * (drawn - begin):.0f} "
            f"| {1000 * (trained_at - begin):.0f} "
            f"| {torch.cuda.max_memory_allocated() / 1e9:.1f} |",
            flush=True,
        )


@app.function(image=image)
@paid
def run_check() -> tuple[int, bytes]:
    checks = Checks()
    strips = []
    with tempfile.TemporaryDirectory() as name, torch.no_grad():
        folder = Path(name)
        check_by_hand(checks)
        file = folder / "made-up.ply"
        write_ply(file, made_up_splat(3000))
        cameras = [
            look_at("from inside", (0, 0, 0), (0, 0, 1), 64),
            look_at("from outside", (3, -2, -2), (0, 0, 3), 64),
        ]
        files = {"converter": file, "web-viewer": file}
        check_against_programs(checks, "made-up splats", files, cameras)
        for scan in ("hornedlizard", "racoonfamily"):
            whole, files = fetch_scan(scan, folder)
            splat = to_tensors(read_ply(whole))
            middle = splat.positions.median(0).values.tolist()
            places = [
                (f"{place} view", np.add(middle, np.multiply((1, 0.8, 1), distance)))
                for place, distance in (("near", 0.8), ("far", 3))
            ]
            small = [look_at(place, eye, middle, 64) for place, eye in places]
            strips += check_against_programs(checks, scan, files, small)
            large = [look_at(place, eye, middle, 320) for place, eye in places]
            measure_distances(f"{scan}, {len(splat.positions):,} splats", splat, large)
            merged = to_tensors(read_ply(files["converter"]))
            measure_distances(f"{scan}, merged to 10,000", merged, large)
        speed_camera = large[0]
    measure_speed(splat, speed_camera)
    check_rows(checks)
    check_several_cameras(checks)
    check_colours_alone(checks)
    check_picked_rows(checks)
    check_recovery(checks)
    sheet = BytesIO()
    picture = np.vstack(strips)[..., :3]
    Image.fromarray((picture.clip(0, 1) * 255).round().astype(np.uint8)).save(
        sheet, "webp", quality=80
    )
    return checks.failed, sheet.getvalue()


def main() -> None:
    job = Job(
        name="check-renderer",
        work="shared base",
        note="the checks of the renderer",
        gpu="T4",
        expected_minutes=6,
        max_minutes=15,
        cores=4,
        memory_gib=16,
    )
    [(failed, sheet)] = run_job(job, run_check, [()])
    SHEET.write_bytes(sheet)
    if failed:
        sys.exit(f"{failed} checks failed.")
    print("All checks hold.")
