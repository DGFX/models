import modal

GSPLAT_COMMIT = "512d366b67073d77ca099ede742683c165dfc23b"
GEOCALIB = (
    "git+https://github.com/cvg/GeoCalib@1dedb29f94fc11b896c5f572005978aeebccd67f"
)
GEOCALIB_WEIGHTS = (
    "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar"
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.13")
    .apt_install("git", "build-essential")
    .uv_pip_install(
        "torch==2.14.1",
        "torchvision==0.29.1",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .uv_pip_install(
        "numpy==2.5.5", "ninja", "jaxtyping", "rich", "nvtx", "setuptools", "wheel"
    )
    .run_commands(
        "CC=gcc CXX=g++ MAX_JOBS=16 "
        "BUILD_EXPERIMENTAL=0 BUILD_2DGS=0 BUILD_3DGUT=0 NUM_CHANNELS=3,4,8,16,24,32 "
        "TORCH_CUDA_ARCH_LIST='7.5;8.0;9.0+PTX' "
        "python -m pip install --no-build-isolation "
        f"git+https://github.com/nerfstudio-project/gsplat@{GSPLAT_COMMIT}"
    )
    .uv_pip_install("pillow==13.0.0")
)
picker_image = (
    gpu_image.uv_pip_install("scipy", "kornia", "opencv-python-headless", "pillow")
    .run_commands(
        f"python -m pip install --no-deps {GEOCALIB}",
        'mkdir -p /models && python -c "import urllib.request; '
        f"urllib.request.urlretrieve('{GEOCALIB_WEIGHTS}', '/models/geocalib-pinhole.tar')\"",
        "sha256sum /models/geocalib-pinhole.tar",
    )
    .add_local_python_source("shared", "models")
)
