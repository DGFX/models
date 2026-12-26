import modal

GSPLAT_COMMIT = "512d366b67073d77ca099ede742683c165dfc23b"
FUSED_SSIM_COMMIT = "a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"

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
    .run_commands(
        "CC=gcc CXX=g++ CUDA_ARCHITECTURES='75;80;90' "
        "python -m pip install --no-build-isolation "
        f"git+https://github.com/rahul-goel/fused-ssim@{FUSED_SSIM_COMMIT}"
    )
    .uv_pip_install("scipy==1.18.1")
)
