#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
instal_comfyui.py
=================================================================
STEP 1 of 3. Installs ComfyUI and the ComfyUI-Manager node.

What was done here for SPEED and against CONFLICTS:
  * the venv is created with `uv` instead of `virtualenv` — installing packages
    is many times faster (uv installs torch and dependencies in parallel).
  * Python 3.12 — stable wheels for torch cu130, a fast
    interpreter. It uses the CPython managed by uv (we don't depend on
    whatever happens to be in the Kaggle image).
  * torch is built for CUDA 13.0 (cu130) — the Kaggle driver (580.x) supports it,
    and ComfyUI 0.24 enables optimized CUDA operations on it (cu128
    gave a warning and a slower path). Verified on 2× T4.
  * we do NOT install xformers: the latest xformers builds contain no kernels for
    Turing (T4, compute 7.5) and only slow things down.
  * SageAttention-SM75-path (github.com/THE-ANGEL-AI/SageAttention-SM75-path):
    a fork with Turing (sm_75) support via the CUDA kernel
    `sageattn_qk_int8_pv_fp16_cuda_sm75`. It is installed at runtime
    from start.py (plain pip, not uv — uv builds CUDA extensions poorly).
    If it fails to install — fall back to split-cross-attention.
  * Attention on T4: --use-sage-attention if Sage is installed,
    otherwise --use-split-cross-attention.
  * We do NOT install tensorflow or old diffusers/transformers — they pull in
    their own versions of CUDA/numerical libraries and conflict. Modern
    versions will arrive with the custom nodes' requirements (step 2).

Run (in the notebook):  !python instal/instal_comfyui.py

The script is IDEMPOTENT: each step first checks whether it is already done
(is uv installed? is the venv intact? is torch with CUDA in place? are the repos cloned?),
and skips unnecessary work. It is safe to re-run.

All the path/uv/venv logic lives in the shared module kaggle_env.py — the single
source of truth for all three steps (including the uv persistence fix).
=================================================================
"""

import os
import shutil
import subprocess
import sys

# The shared module sits next to this file — import it by absolute path,
# independent of the current directory (when run as `!python instal/instal_comfyui.py`).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_env as ke
from kaggle_env import (
    HOME_DIR, COMFY_DIR, VENV_PYTHON,
    log, warn, step, run, uv_pip_install,
    install_python,
)

# ----------------------------------------------------------------------
# Parameters specific to step 1 only (paths/uv/venv are in kaggle_env.py).
# ----------------------------------------------------------------------
# CUDA 13.0: the Kaggle driver (580.x) supports it, and ComfyUI 0.24 on cu130
# enables optimized CUDA operations (cu128 gave a warning and a slow path).
# Verified on 2× T4: both GPUs work, the warning disappears.
# If you need to roll back to 12.8 — install cu128.
TORCH_INDEX  = "https://download.pytorch.org/whl/cu130"  # CUDA 13.0

COMFYUI_REPO = "https://github.com/Comfy-Org/ComfyUI.git"
COMFYUI_TAG  = "v0.46.0"
MANAGER_REPO = "https://github.com/ltdrdata/ComfyUI-Manager.git"


# ----------------------------------------------------------------------
# 1. System packages (ffmpeg for nodes with video/previews).
# ----------------------------------------------------------------------
def install_system_packages():
    step("System packages (ffmpeg)")
    if shutil.which("ffmpeg"):
        log("ffmpeg is already installed (skipping apt)")
        return
    run("apt-get update -qq", check=False)
    run("apt-get install -y -qq ffmpeg", check=False)


# ----------------------------------------------------------------------
# 2. uv + venv (all the logic is in kaggle_env, here only the sequence).
# ----------------------------------------------------------------------
def setup_uv_venv():
    install_python()


# ----------------------------------------------------------------------
# 3. PyTorch for CUDA 13.0 (the key to generation speed).
# ----------------------------------------------------------------------
def install_torch():
    step("PyTorch for CUDA 13.0 (cu130)")
    if ke.torch_cuda_ok():
        log("torch with working CUDA is already installed (reinstall skipped)")
    else:
        uv_pip_install(
            "torch==2.11.0", "torchvision==0.26.0", "torchaudio==2.11.0",
            extra_args=["--index-url", TORCH_INDEX],
        )

    # nvidia-ml-py — torch imports pynvml (a module from nvidia-ml-py).
    # Install it right away so torch.cuda doesn't stumble.
    uv_pip_install("nvidia-ml-py")
    # NB: we do NOT remove the pynvml redirector here — it may get reinstalled
    # when ComfyUI/nodes are installed. Final cleanup is in main().

    # Check that torch sees CUDA — catch the problem right away, not at launch.
    run([VENV_PYTHON, "-c",
         "import torch; "
         "print('Torch:', torch.__version__); "
         "print('CUDA build:', torch.version.cuda); "
         "print('CUDA available:', torch.cuda.is_available()); "
         "print('GPU count:', torch.cuda.device_count())"],
        check=False)


# ----------------------------------------------------------------------
# 4. ComfyUI: clone + its dependencies.
# ----------------------------------------------------------------------
def install_comfyui():
    step("ComfyUI (pinned to v0.46.0)")
    if not os.path.exists(COMFY_DIR):
        run(["git", "clone", "--branch", "v0.46.0", "--depth", "1", COMFYUI_REPO, COMFY_DIR])
    else:
        run(["git", "-C", COMFY_DIR, "fetch", "--tags", "--depth", "1", "origin", "tag", "v0.46.0"], check=False)
        run(["git", "-C", COMFY_DIR, "checkout", "v0.46.0"], check=False)

    uv_pip_install("-r", f"{COMFY_DIR}/requirements.txt")
    log("ComfyUI v0.46.0 and its dependencies are installed")



# ----------------------------------------------------------------------
# 5. ComfyUI-Manager (the node manager — installed here per the spec).
# ----------------------------------------------------------------------
def install_manager():
    step("ComfyUI-Manager node")
    manager_dir = f"{COMFY_DIR}/custom_nodes/ComfyUI-Manager"
    if not os.path.exists(manager_dir):
        run(["git", "clone", MANAGER_REPO, manager_dir])
    else:
        run(["git", "-C", manager_dir, "pull"], check=False)

    req = f"{manager_dir}/requirements.txt"
    if os.path.exists(req):
        uv_pip_install("-r", req)
    log("ComfyUI-Manager installed")


# ----------------------------------------------------------------------
# 6. A small set of common packages useful to most nodes.
#    (Modern versions, no old pins — to avoid conflicts.)
# ----------------------------------------------------------------------
def install_common_extras():
    step("Common helper packages")
    uv_pip_install(
        "nvidia-ml-py",   # GPU monitoring (Crystools)
        "einops",
        "omegaconf",
        "timm",
        "mediapy",
        "loguru",
        "imageio[ffmpeg]", "opencv-python", "ffmpeg-python",
    )
    log("Helper packages installed")


def main():
    step("STEP 1: installing ComfyUI and Manager (uv + torch cu130)")
    os.chdir(HOME_DIR)

    install_system_packages()
    setup_uv_venv()
    install_torch()
    install_comfyui()
    install_manager()
    install_common_extras()

    # Final cleanup of the pynvml redirector AFTER all installs.
    # If some requirements.txt pulls in pynvml as a dependency,
    # it gets installed back. Only a final uninstall guarantees
    # a clean state before launching ComfyUI.
    uv_pip_install("nvidia-ml-py")
    run(["uv", "pip", "uninstall", "--python", VENV_PYTHON, "-q", "pynvml"],
        check=False)

    log("DONE. ComfyUI is installed. Now run: !python instal/instal_castom_node.py")


if __name__ == "__main__":
    main()
