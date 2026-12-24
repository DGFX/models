from pathlib import Path

import modal

SPLAT_TOOLS = "/opt/splats"
SPLAT_TRANSFORM = f"{SPLAT_TOOLS}/node_modules/.bin/splat-transform"
REPO = Path(__file__).parents[2]

splat_image = modal.Image.from_registry(
    "node:22-trixie-slim", add_python="3.12"
).run_commands(
    f"npm install --prefix {SPLAT_TOOLS} "
    "@playcanvas/splat-transform@3.13.1 playcanvas@2.24.3"
)


def with_scripts(image: modal.Image, *folders: str) -> modal.Image:
    for folder in folders:
        image = image.add_local_dir(
            REPO / folder, f"{SPLAT_TOOLS}/{folder}", ignore=["**/*", "!**/*.mjs"]
        )
    return image
