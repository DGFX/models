from shared.gpu_image import gpu_image

DA3_CODE = "https://github.com/ByteDance-Seed/Depth-Anything-3"
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
DA3_WEIGHTS = {
    "DA3METRIC-LARGE": (
        "4010e39f3634a45bc60553321fb49fb760bd594e",
        "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776",
    ),
    "DA3MONO-LARGE": (
        "f465978e618db8cc79c83b8bbf24964857db1875",
        "7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960",
    ),
    "DA3-BASE": (
        "f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
        "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5",
    ),
}

photo_image = (
    gpu_image.apt_install("curl")
    .uv_pip_install(
        "einops==0.8.2", "addict==2.4.0", "omegaconf==2.4.0", "safetensors==0.8.0"
    )
    .run_commands(
        f"git init -q /da3 && git -C /da3 fetch -q --depth 1 {DA3_CODE} {DA3_COMMIT} "
        "&& git -C /da3 checkout -q FETCH_HEAD",
        "echo /da3/src > "
        "$(python -c 'import site; print(site.getsitepackages()[0])')/da3.pth",
        *(
            f"curl -fsSL --create-dirs -o /weights/{name}.safetensors "
            f"https://huggingface.co/depth-anything/{name}/resolve/{revision}/"
            "model.safetensors && "
            f"echo '{checksum}  /weights/{name}.safetensors' | sha256sum --check"
            for name, (revision, checksum) in DA3_WEIGHTS.items()
        ),
    )
)
