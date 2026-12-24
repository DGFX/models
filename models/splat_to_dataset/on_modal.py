"""Where the proofs run on Modal, and the scenes that they use."""

from pathlib import Path, PurePosixPath

import modal

from shared.camera_picker.image import with_camera_picker
from shared.gpu_image import gpu_image

COUNT = 100
WORK = Path("/work")
COMPARED = WORK / "compare"
OBJECTS, PLACES = Path("/scenes/uco3d"), Path("/scenes/wanderland")
SCENES = {
    "tricycle": OBJECTS / "74-1379-27044",
    "flamingo": OBJECTS / "1-73667-47637",
    "room": PLACES / "1lQJRxrfJTHDpuCwvBFzrvhI6zw-2BNw2",
    "street with floaters": PLACES / "1XW46xzfgH7yT7f00X1t6Yqs74LMnEOa9",
    "nature": PLACES / "1DwNsijugp2UuiWVAQADBWxXv8hWM24Cy",
}

image = with_camera_picker(gpu_image).add_local_python_source("shared", "models")
own_volume = modal.Volume.from_name(
    "dgfx-models-splat-to-dataset", create_if_missing=True
)
volumes: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    "/scenes": modal.Volume.from_name("dgfx-models-training-scenes").with_mount_options(
        read_only=True
    ),
    str(WORK): own_volume,
}
