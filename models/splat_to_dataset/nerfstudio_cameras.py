"""Runs in the Python 3.10 of Nerfstudio: saves the cameras as Nerfstudio loads them."""

import sys
from pathlib import Path

import numpy as np
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig

SETTINGS = {
    "default": {},
    "still": {
        "orientation_method": "none",
        "center_method": "none",
        "auto_scale_poses": False,
    },
}


def main() -> None:
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    found = {}
    for name, settings in SETTINGS.items():
        config = NerfstudioDataParserConfig(
            data=folder, load_3D_points=True, eval_mode="all", **settings
        )
        loaded = config.setup().get_dataparser_outputs("train")
        found[f"{name}_names"] = [path.name for path in loaded.image_filenames]
        found[f"{name}_poses"] = loaded.cameras.camera_to_worlds.numpy()
        found[f"{name}_focal"] = loaded.cameras.fx[:, 0].numpy()
        found[f"{name}_points"] = loaded.metadata["points3D_xyz"].numpy()
        found[f"{name}_transform"] = loaded.dataparser_transform.numpy()
        found[f"{name}_scale"] = loaded.dataparser_scale
        found[f"{name}_depths"] = len(loaded.metadata["depth_filenames"])
    np.savez(target, **found)


if __name__ == "__main__":
    main()
