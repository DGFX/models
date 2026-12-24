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
    target.mkdir(parents=True)
    for name, settings in SETTINGS.items():
        config = NerfstudioDataParserConfig(
            data=folder, load_3D_points=True, eval_mode="all", **settings
        )
        loaded = config.setup().get_dataparser_outputs("train")
        np.savez(
            target / f"{name}.npz",
            names=[path.name for path in loaded.image_filenames],
            poses=loaded.cameras.camera_to_worlds.numpy(),
            focal=loaded.cameras.fx[:, 0].numpy(),
            points=loaded.metadata["points3D_xyz"].numpy(),
            transform=loaded.dataparser_transform.numpy(),
            scale=loaded.dataparser_scale,
            depths=len(loaded.metadata["depth_filenames"]),
        )


if __name__ == "__main__":
    main()
