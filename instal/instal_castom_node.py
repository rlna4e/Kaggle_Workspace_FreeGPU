#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
instal_castom_node.py
=================================================================
STEP 2 of 3. Installs custom nodes and creates symlinks to
models (as in the original notebook, but without conflicts).

The main change against slowness on multi-GPU:
  * Instead of the ComfyBootlegOffload.py hack, the official node
    ComfyUI-MultiGPU (DisTorch2) is installed. The old gist and DisTorch2 both patch
    layer offloading and CONFLICT with each other — hence the long generation
    on two T4s. We keep only ComfyUI-MultiGPU.

The list of nodes and the list of model links are placed at the top — edit them there,
you add models and nodes manually.

Run (in the notebook):  !python instal/instal_castom_node.py

Before running, the script checks that STEP 1 is done (uv is present, a working venv
and the ComfyUI/custom_nodes folder). If not — it exits with a clear hint.
Path/uv/venv logic is in the shared module kaggle_env.py.
=================================================================
"""

import os
import subprocess
import sys

# Shared module next to the file — single source of truth (paths, uv, venv).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_env import (
    COMFY_DIR, NODES_DIR, VENV_PYTHON,
    log, warn, step, run,
    install_python,
)

# ----------------------------------------------------------------------
# LIST OF CUSTOM NODES  (name -> git repository).
# Add/remove nodes right here.
# ----------------------------------------------------------------------
CUSTOM_NODES = {
    "ComfyUI-Crystools":  "https://github.com/crystian/ComfyUI-Crystools.git",
    #"ComfyUI-GGUF":       "https://github.com/rlna4e/ComfyUI-GGUF-Next.git",
    "ComfyUI-Logic":      "https://github.com/theUpsider/ComfyUI-Logic.git",
    "comfy-image-saver":  "https://github.com/giriss/comfy-image-saver.git",
    # Official multi-GPU node (DisTorch2). Replaces ComfyBootlegOffload.py.
    #"ComfyUI-MultiGPU":   "https://github.com/pollockjj/ComfyUI-MultiGPU.git",
    # KJNodes — a big set of utility nodes (masks, latents, pipelines, etc.).
    "ComfyUI-KJNodes":    "https://github.com/kijai/ComfyUI-KJNodes.git",
    # FL-CosyVoice3 — speech synthesis/cloning (TTS) inside the ComfyUI graph.
    "ComfyUI_FL-CosyVoice3": "https://github.com/filliptm/ComfyUI_FL-CosyVoice3.git",
    # Ltx 2.3 Director
    "WhatDreamsCost-ComfyUI": "https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI.git",
    # LTX2 MultiGPU — a custom node by THE-ANGEL-AI.
    # Original development from scratch: Hybrid Split Loader for LTX 2.3 GGUF on 2×T4 (Kaggle).
    "ComfyUI-LTX2-MultiGPU": "https://github.com/rlna4e/ComfyUI-LTX2-MultiGPU.git",
}

# ----------------------------------------------------------------------
# SYMLINKS TO MODELS  (source in /kaggle/input -> ComfyUI folder).
# This is your section: change the paths to match your datasets/models.
# ----------------------------------------------------------------------
SYMLINKS = [
    # (Flux3)
    ("/kaggle/input/datasets/noelleambrose/image-models/flux3_image_klein_sd_w4a8_convrot.safetensors",
     f"{COMFY_DIR}/models/diffusion_models/flux3_image_klein_sd_w4a8_convrot.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/Qwen3-VL-4B-Instruct_flux3-Q5_K_M.gguf",
     f"{COMFY_DIR}/models/text_encoders/Qwen3-VL-4B-Instruct_flux3-Q5_K_M.gguf"),

    ("/kaggle/input/datasets/noelleambrose/image-models/flux3-vae.safetensors",
     f"{COMFY_DIR}/models/vae/flux3-vae.safetensors"),

   # ("/kaggle/input/datasets/theangel/flux2-dev32b/Flux_2-Turbo-LoRA_comfyui.safetensors",
    # f"{COMFY_DIR}/models/loras/Flux_2-Turbo-LoRA_comfyui.safetensors"),

    # (Boogu)
    ("/kaggle/input/datasets/noelleambrose/image-models/Boogu-Turbo-V2_dit-Q4_0.gguf",
     f"{COMFY_DIR}/models/unet/Boogu-Turbo-V2_dit-Q4_0.gguf"),

    ("/kaggle/input/datasets/noelleambrose/image-models/qwen3vl_8b_w4a8.safetensors",
     f"{COMFY_DIR}/models/text_encoders/qwen3vl_8b_w4a8.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/z_ae.safetensors",
     f"{COMFY_DIR}/models/vae/z_ae.safetensors"),
 
     # (Qwen 2.1)
    ("/kaggle/input/datasets/noelleambrose/image-models/qwen_image_2.1_turbo_int8_convrot.safetensors",
     f"{COMFY_DIR}/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/qwen3vl_8b_w4a8.safetensors",
     f"{COMFY_DIR}/models/text_encoders/qwen3vl_8b_w4a8.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/qwen_image_2.1_vae_bf16.safetensors",
     f"{COMFY_DIR}/models/vae/qwen_image_2.1_vae_bf16.safetensors"),

      # (mini max h3)
    ("/kaggle/input/datasets/noelleambrose/image-models/MiniMax-H3-FL2VA-Q4_K_M.gguf",
     f"{COMFY_DIR}/models/diffusion_models/MiniMax-H3-FL2VA-Q4_K_M.gguf"),

    ("/kaggle/input/datasets/noelleambrose/image-models/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf",
     f"{COMFY_DIR}/models/text_encoders/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"),

    ("/kaggle/input/datasets/noelleambrose/image-models/pika_h3_flex_fl2va_v1_bf16.safetensors",
     f"{COMFY_DIR}/models/loras/pika_h3_flex_fl2va_v1_bf16.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/minimax_h3_audio_vae_fp32.safetensors",
     f"{COMFY_DIR}/models/vae/minimax_h3_audio_vae_fp32.safetensors"),

    ("/kaggle/input/datasets/noelleambrose/image-models/minimax_h3_video_vae_fp16.safetensors",
     f"{COMFY_DIR}/models/vae/minimax_h3_video_vae_fp16.safetensors")
]


def uv_pip_install_req(req_path):
    """Installs the node's requirements into our venv via uv."""
    result = run(["uv", "pip", "install", "--python", VENV_PYTHON, "-r", req_path], check=False)
    if result and result.returncode != 0:
        warn(f"Installing the node's requirements failed: {req_path}")


def check_prerequisites():
    """Check that STEP 1 is done: uv is present, a working venv and custom_nodes."""
    step("Checking the environment (result of STEP 1)")

    # install_python() installs/repairs uv + venv centrally (including +x).
    install_python()

    if not os.path.exists(NODES_DIR):
        raise RuntimeError(
            f"Folder {NODES_DIR} not found. "
            "Run this first: !python instal/instal_comfyui.py"
        )
    log("Environment ready: uv, venv and ComfyUI are in place")


# ----------------------------------------------------------------------
# Installing a single node: clone (or pull) + its requirements.
# ----------------------------------------------------------------------
def install_node(name, repo):
    target = os.path.join(NODES_DIR, name)
    if not os.path.exists(target):
        run(["git", "clone", repo, target])
    else:
        # If the remote URL changed (the fork moved) — update it
        cur = subprocess.run(
            ["git", "-C", target, "remote", "get-url", "origin"],
            capture_output=True, text=True).stdout.strip()
        if cur != repo:
            warn(f"Remote URL change: {cur} → {repo}")
            run(["git", "-C", target, "remote", "set-url", "origin", repo])
        run(["git", "-C", target, "pull"], check=False)

    req = os.path.join(target, "requirements.txt")
    if os.path.exists(req):
        uv_pip_install_req(req)
    log(f"Node ready: {name}")


# ----------------------------------------------------------------------
# Creating a symlink to a model (idempotent).
# ----------------------------------------------------------------------
def make_symlink(src, dst):
    if not os.path.exists(src):
        warn(f"Source not found, skipping: {src}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)            # recreate so the link is always up to date
    os.symlink(src, dst)
    log(f"Link: {os.path.basename(dst)}")


# ----------------------------------------------------------------------
# Auto-inserting SageAttention-T4 into the workflow
# ----------------------------------------------------------------------
def inject_sageattn_into_workflows():
    print()
    print('\033[96m=== Auto-inserting SageAttention-T4 into the workflow ===\033[0m', flush=True)

    sage_node_dir = os.path.join(NODES_DIR, 'SageAttention-T4')
    if not os.path.isdir(sage_node_dir):
        warn('SageAttention-T4 node not found in custom_nodes — skipping')
        return

    injector = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'scripts', 'inject_sageattn_workflow.py'
    )

    if not os.path.exists(injector):
        warn(f'Injector not found: {injector}')
        log('Add the SageAttention-T4 node manually or re-run the script')
        return

    workflows_dir = os.path.join(COMFY_DIR, 'user', 'default', 'workflows')
    if not os.path.isdir(workflows_dir):
        warn(f'Workflow folder not found: {workflows_dir}')
        log('Add the SageAttention-T4 node manually or save the workflow and re-run the script')
        return

    run([sys.executable, injector, workflows_dir], check=False)


def patch_multigpu():
    distorch_path = "/kaggle/working/ComfyUI/custom_nodes/ComfyUI-MultiGPU/distorch_2.py"
    if os.path.exists(distorch_path):
        with open(distorch_path, "r") as f:
            content = f.read()
        old_line = "from comfy.model_management import VRAMState, vram_state, lowvram_available, MIN_WEIGHT_MEMORY_RATIO"
        new_line = (
            "from comfy.model_management import VRAMState, vram_state, MIN_WEIGHT_MEMORY_RATIO\n"
            "    try:\n"
            "        from comfy.model_management import lowvram_available\n"
            "    except ImportError:\n"
            "        lowvram_available = (vram_state == VRAMState.LOW_VRAM)"
        )
        if old_line in content:
            with open(distorch_path, "w") as f:
                f.write(content.replace(old_line, new_line))
            log("Patched ComfyUI-MultiGPU for ComfyUI 0.47.0+")


def main():
    step("STEP 2: custom nodes + model links")

    check_prerequisites()

    step("Installing custom nodes")
    for name, repo in CUSTOM_NODES.items():
        install_node(name, repo)

    step("Symlinks to models")
    for src, dst in SYMLINKS:
        make_symlink(src, dst)

    patch_multigpu()

    log("DONE. Nodes and models are in place. Now run: %run instal/start.py")
    # SageAttention-T4 workflow injection happens later in start.py (after symlink creation)


if __name__ == "__main__":
    main()


