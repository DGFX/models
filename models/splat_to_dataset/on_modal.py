"""Where the proofs run on Modal, and the scenes that they use."""

from pathlib import Path, PurePosixPath

import modal

from shared.camera_picker.image import with_camera_picker
from shared.gpu_image import gpu_image

COUNT = 100
WORK = Path("/work")
COMPARED = WORK / "compare"
OBJECTS = Path("/scenes/uco3d")
SCENES = {
    "tricycle": OBJECTS / "74-1379-27044",
    "bun": OBJECTS / "1-96184-18107",
    "empty room": WORK / "scenes" / "11RJ4JOdXaDyGqkcyILY-RlltY3pnbPwO",
    "place with floaters": WORK / "scenes" / "1JchhI35-7G_50NBwiqziTcMeebhEPqkU",
    "large place": WORK / "scenes" / "1oamAvfZtpNHRRCTajLMU5PD04GY77Xlr",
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
