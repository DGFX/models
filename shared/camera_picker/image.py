import modal

GEOCALIB = (
    "git+https://github.com/cvg/GeoCalib@1dedb29f94fc11b896c5f572005978aeebccd67f"
)
GEOCALIB_WEIGHTS = "/models/geocalib-pinhole.tar"
WEIGHTS_ADDRESS = (
    "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar"
)
WEIGHTS_SHA256 = "86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac"


def with_camera_picker(image: modal.Image) -> modal.Image:
    """Adds what the camera picker needs to an image that has torch and gsplat."""
    return image.uv_pip_install(
        "scipy", "kornia", "opencv-python-headless", "pillow"
    ).run_commands(
        f"python -m pip install --no-deps {GEOCALIB}",
        'mkdir -p /models && python -c "import urllib.request; '
        f"urllib.request.urlretrieve('{WEIGHTS_ADDRESS}', '{GEOCALIB_WEIGHTS}')\"",
        f"echo '{WEIGHTS_SHA256}  {GEOCALIB_WEIGHTS}' | sha256sum --check",
    )
