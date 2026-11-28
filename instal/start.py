#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
start.py
================================================================
SINGLE ENTRY POINT for launching ComfyUI on Kaggle.

Everything in one: %run instal/start.py
  * checks on its own what is missing
  * installs ComfyUI / torch / custom nodes / models on its own
  * launches ComfyUI + Cloudflare tunnel + SageAttention + keep-alive on its own

No manual steps. One cell — the full pipeline.

Architecture (all modules in instal/):
  * start.py           — thin entry point (only setup_env + handing off to the launcher)
  * kaggle_env.py      — paths, venv, uv (single source of truth)
  * launcher.py        — ComfyLauncher (checks, installing what is missing, lifecycle)
  * logging_ui.py      — LogManager (UI + log throttling)
  * sage_installer.py  — SageAttention-SM75 (Turing T4)
================================================================
"""

import importlib
import os
import shutil
import subprocess
import sys

# ----------------------------------------------------------------------
# 0. Determine the root of instal/
# ----------------------------------------------------------------------
try:
    _KE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _KE_DIR = "/kaggle/working/instal"
sys.path.insert(0, _KE_DIR)

# ----------------------------------------------------------------------
# 1. git pull — update the code from the repository
#    Runs BEFORE the cache is cleared, so the fresh files are already on disk.
# ----------------------------------------------------------------------
try:
    _r = subprocess.run(
        ["git", "-C", _KE_DIR, "pull", "--ff-only"],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if _r.returncode == 0:
        _out = (_r.stdout + _r.stderr).strip()
        if "Already up to date" not in _out and "Already up-to-date" not in _out:
            print("⚙️ [start] git pull: code updated from the repository")
    else:
        print(f"⚙️ [start] git pull: {_r.stderr.strip()[:120]}")
except Exception as _exc:
    print(f"⚙️ [start] git pull failed: {_exc}")

# ----------------------------------------------------------------------
# 2. Reset the stale module cache and .pyc
#    After git pull the fresh files are on disk. Clear out everything that may have
#    been cached in memory (sys.modules) and on disk (__pycache__).
# ----------------------------------------------------------------------

# 2a. Remove instal modules from memory — Python will re-read the fresh .py files.
for _mod_name in list(sys.modules.keys()):
    if _mod_name in (
        "kaggle_env", "logging_ui", "launcher", "sage_installer",
        "instal_comfyui", "instal_castom_node",
    ):
        del sys.modules[_mod_name]

# 2b. Clean all __pycache__ recursively — a stale .pyc survives git pull,
#     and Python may not recompile if the timestamp matches.
for _root, _dirs, _files in os.walk(_KE_DIR):
    if "__pycache__" in _dirs:
        shutil.rmtree(os.path.join(_root, "__pycache__"), ignore_errors=True)
        _dirs.remove("__pycache__")

# 2c. Invalidate the importlib finders' cache — so they re-read the files
#     from disk instead of returning a stale spec from the internal cache.
importlib.invalidate_caches()

import kaggle_env as ke

# Set the UV_* env variables and add /kaggle/working/bin to PATH.
# Without this `uv pip install` fails after a Kaggle session restart.
ke.setup_env()


# ----------------------------------------------------------------------
# 2. Launch — all the heavy work is in launcher.py
# ----------------------------------------------------------------------
def launch():
    """Hands control over to ComfyLauncher. It installs everything
    needed (ComfyUI, torch, nodes) on its own and starts the service."""
    os.chdir(ke.HOME_DIR)

    from launcher import ComfyLauncher
    return ComfyLauncher().launch()


# On `%run start.py` we launch automatically.
if __name__ == "__main__":
    launch()
