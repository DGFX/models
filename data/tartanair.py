import re
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import cv2
import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import (
    SCENES,
    CopiedScene,
    Expected,
    FailedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteZip, list_hugging_face_files
from data.scene import SceneFacts, SceneWriter, spread
from shared.cameras import Camera, rotation_matrix
from shared.modal_jobs import paid

REPOSITORY = "theairlabcmu/tartanair2"
REVISION = "b0741b7ff88f097bf1f9a066bb34f2bb1a0bf20d"
NO_GEOMETRY = 65504
# The poses have x forward, y right and z down, COLMAP has x right, y down, z forward.
COLMAP_FROM_NED = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
MACHINE = Machine(cores=1, memory_gib=1, max_containers=10)

# Rooms have the two paths that share the least of the room. The other worlds have the
# path with the fewest dark photos, and of equal ones the shortest, because its photos
# are closest together. Paths in which half of the photos are almost black are left out.
# The first five show every kind.
PATHS: dict[str, Literal["room", "street", "nature", "building"]] = {
    "AmericanDiner_P002": "room",
    "AmericanDiner_P004": "room",
    "Downtown_P007": "street",
    "ForestEnv_P010": "nature",
    "AbandonedFactory_P009": "building",
    "AbandonedFactory2_P000": "room",
    "AbandonedFactory2_P001": "room",
    "ArchVizTinyHouseDay_P000": "room",
    "ArchVizTinyHouseDay_P001": "room",
    "CoalMine_P004": "room",
    "CoalMine_P005": "room",
    "CountryHouse_P000": "room",
    "CountryHouse_P001": "room",
    "Hospital_P004": "room",
    "Hospital_P009": "room",
    "House_P002": "room",
    "House_P007": "room",
    "Office_P000": "room",
    "Office_P005": "room",
    "OldBrickHouseDay_P002": "room",
    "OldBrickHouseDay_P003": "room",
    "Restaurant_P004": "room",
    "Restaurant_P007": "room",
    "RetroOffice_P000": "room",
    "RetroOffice_P003": "room",
    "Supermarket_P004": "room",
    "Supermarket_P005": "room",
    "AncientTowns_P002": "street",
    "Apocalyptic_P001": "street",
    "JapaneseAlley_P004": "street",
    "JapaneseCity_P006": "street",
    "ModernCityDowntown_P003": "street",
    "NordicHarbor_P001": "street",
    "OldTownWinter_P001": "street",
    "UrbanConstruction_P003": "street",
    "VictorianStreet_P005": "street",
    "AmusementPark_P004": "nature",
    "SeasonalForestSpring_P002": "nature",
    "ShoreCaves_P008": "nature",
    "TerrainBlending_P001": "nature",
    "CastleFortress_P005": "building",
    "Fantasy_P003": "building",
    "IndustrialHangar_P005": "building",
    "ModularNeighborhoodIntExt_P008": "building",
}

app = modal.App(image=image, volumes={str(SCENES): volume})


def parse_camera(photo: str, pose: str) -> Camera:
    x, y, z, turn_x, turn_y, turn_z, turn_w = map(float, pose.split())
    camera_to_world = rotation_matrix((turn_w, turn_x, turn_y, turn_z))
    rotation = COLMAP_FROM_NED @ camera_to_world.T
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = -rotation @ (x, y, z)
    return Camera(
        name=photo,
        width=640,
        height=640,
        focal=(320, 320),
        centre=(320, 320),
        world_to_camera=world_to_camera,
    )


def decode_depth(content: bytes) -> NDArray[np.float32]:
    """The four 8-bit channels of a pixel are the bytes of one float."""
    pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
    depth = np.ascontiguousarray(pixels).view("<f4")[..., 0]
    return np.where(depth < NO_GEOMETRY, depth, 0)


def write_path(scene: str, writer: SceneWriter) -> SceneFacts:
    world, path = scene.split("_")
    files = list_hugging_face_files(REPOSITORY, REVISION, f"{world}/Data_easy")
    photos = RemoteZip(files[f"{world}/Data_easy/image_lcam_front.zip"])
    depth_maps = RemoteZip(files[f"{world}/Data_easy/depth_lcam_front.zip"])
    folder = f"{world}/Data_easy/{path}"

    photo_path = re.compile(rf"{folder}/image_lcam_front/(\d+)_lcam_front\.png")
    numbers = sorted(
        match[1] for match in map(photo_path.fullmatch, photos.members) if match
    )
    poses = photos.read(f"{folder}/pose_lcam_front.txt").decode().splitlines()
    pose_of = dict(zip(numbers, poses, strict=True))

    def write_photo(number: str) -> None:
        photo = f"{number}.jpg"
        depth = depth_maps.read(
            f"{folder}/depth_lcam_front/{number}_lcam_front_depth.png"
        )
        writer.write_photo(
            photo,
            photos.read(f"{folder}/image_lcam_front/{number}_lcam_front.png"),
            camera=parse_camera(photo, pose_of[number]),
            depth=decode_depth(depth),
        )

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, spread(numbers, 200)))
    return SceneFacts(
        url=f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}/{world}",
        revision=REVISION,
        licence="CC BY 4.0",
        credit="TartanAir-V2, Wang et al., doi.org/10.57967/hf/8938",
        kind=PATHS[scene],
        units="metres",
        up=(0, 0, -1),
        notes=[
            "The depth of the sky is a very large value, not an empty one.",
            *(
                f"The scene {other} is another camera path in the same place."
                for other in PATHS
                if other.startswith(f"{world}_") and other != scene
            ),
        ],
    )


@app.function()
@paid
def copy_path(scene: str) -> CopiedScene | FailedScene | None:
    return copy_scene("tartanair", scene, write_path)


def main(first: int | None) -> None:
    # Measured on one path, the size on five.
    expected = Expected(seconds=22, bytes=117e6)
    copy_scenes("tartanair", copy_path, dict.fromkeys(PATHS, expected), MACHINE, first)
