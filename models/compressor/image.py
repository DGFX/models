from pathlib import Path

import modal

from shared.gpu_image import gpu_image as gsplat_image

TOOLS = Path("/opt/splats")
SCENES = Path("/scenes")
REPO = Path(__file__).parents[2]
OUR_FOLDER = "models/compressor"
PACKAGE = TOOLS / "node_modules/@playcanvas/splat-transform"

SPLAT_TRANSFORM = "@playcanvas/splat-transform@3.13.1"
KISS_GS = (
    "https://github.com/OpsiClear/KissGsVanilla/archive/"
    "5d5212a33a45a6668beb822f17b4b2d88e0f5f8a.tar.gz"
)
NODE = "https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.gz"
NODE_SHA256 = "041b90ba23e6cdf953295aa9eb437e4eba1e161eb492d52b63c1860ae428a463"
BLOCK_LINE = "^const BLOCK_SIZE = 1 << 21;$"
ONE_BLOCK_LINE = "const BLOCK_SIZE = 1 << 23;"

scene_volume = modal.Volume.from_name(
    "dgfx-models-compressor-scenes", create_if_missing=True
)


def with_tools(image: modal.Image) -> modal.Image:
    return image.run_commands(
        f"npm install --prefix {TOOLS} --ignore-scripts {SPLAT_TRANSFORM}",
        f"test $(grep -c '{BLOCK_LINE}' {PACKAGE}/dist/cli.mjs) = 1",
        f"sed 's/{BLOCK_LINE}/{ONE_BLOCK_LINE}/' {PACKAGE}/dist/cli.mjs "
        f"> {PACKAGE}/dist/cli-one-block.mjs",
        f"sed 's/cli.mjs/cli-one-block.mjs/' {PACKAGE}/bin/cli.mjs "
        f"> {PACKAGE}/bin/cli-one-block.mjs",
        f"chmod +x {PACKAGE}/bin/cli-one-block.mjs",
        f"ln -s {PACKAGE}/bin/cli.mjs /usr/local/bin/splat-transform",
        f"ln -s {PACKAGE}/bin/cli-one-block.mjs "
        "/usr/local/bin/splat-transform-one-block",
    ).uv_pip_install("numpy==2.5.5", "pillow==13.0.0", "scipy==1.18.1", KISS_GS)


def with_cuda_palette(image: modal.Image) -> modal.Image:
    script = TOOLS / "patch-palette.mjs"
    search = TOOLS / OUR_FOLDER / "cuda-palette.mjs"
    return image.add_local_file(
        REPO / OUR_FOLDER / script.name, str(script), copy=True
    ).run_commands(
        f"node {script} {PACKAGE} {search}",
        f"ln -s {PACKAGE}/bin/cli-cuda.mjs /usr/local/bin/splat-transform-cuda",
    )


def with_our_code(image: modal.Image) -> modal.Image:
    here = REPO / OUR_FOLDER
    return (
        image.add_local_python_source("shared")
        .add_local_dir(here, f"/root/{OUR_FOLDER}", ignore=["**/*", "!**/*.py"])
        .add_local_dir(here, f"{TOOLS}/{OUR_FOLDER}", ignore=["**/*", "!**/*.mjs"])
    )


tools_image = with_our_code(
    with_tools(
        modal.Image.from_registry(
            "node:22-bookworm-slim", add_python="3.13"
        ).apt_install("ca-certificates")
    )
)

gpu_image = with_our_code(
    with_cuda_palette(
        with_tools(
            gsplat_image.apt_install("ca-certificates", "curl")
            .env({"TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1"})
            .uv_pip_install("lpips==0.1.4", "torchmetrics==1.9.0")
            .run_commands(
                'python -c "import lpips; '
                "[lpips.LPIPS(net=name) for name in ('alex', 'vgg')]\"",
                f"curl -fsSL -o /tmp/node.tar.gz {NODE}",
                f"echo '{NODE_SHA256}  /tmp/node.tar.gz' | sha256sum --check",
                "tar -xzf /tmp/node.tar.gz -C /usr/local --strip-components=1",
            )
        )
    )
)
