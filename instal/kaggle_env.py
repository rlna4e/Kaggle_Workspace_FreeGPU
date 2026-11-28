#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kaggle_env.py
=================================================================
COMMON MODULE (single source of truth) for all three installation steps of
ComfyUI on Kaggle: instal_comfyui.py, instal_castom_node.py, start.py.

Why it is needed
--------------
Previously the logic of "paths + installing uv + checking the venv + repairing +x" was
DUPLICATED across three files with discrepancies. The discrepancies broke
surviving a Kaggle session restart. Now everything is in one place.

Main reliability idea: ALL uv state lives in /kaggle/working —
the only directory that survives a Kaggle session restart:

    UV_INSTALL_DIR        (the uv binary itself)   -> /kaggle/working/bin
    UV_PYTHON_INSTALL_DIR (base CPython)           -> /kaggle/working/uv-python
    UV_CACHE_DIR          (wheels, incl. torch)    -> /kaggle/working/uv-cache
    venv                                          -> /kaggle/working/venv

After a Kaggle restart the files stay in place but lose the execute bit
(+x). So the only repair needed is to restore +x (repair_venv_perms),
and NOT to reinstall uv/torch from scratch.

KEY FIX: uv is installed via the UV_INSTALL_DIR environment variable.
Previously the `--bin-dir` flag was used, which the uv installer DOES NOT have —
it was silently ignored, and uv ended up in ~/.local/bin (NOT persistent),
vanished after a restart, and everything had to be reinstalled.
=================================================================
"""

import os
import shutil
import subprocess

# ----------------------------------------------------------------------
# Paths and parameters. Change here — it's picked up in all three scripts.
# ----------------------------------------------------------------------
HOME_DIR      = "/kaggle/working"
VENV_DIR      = f"{HOME_DIR}/venv"
VENV_PYTHON   = f"{VENV_DIR}/bin/python"
COMFY_DIR     = f"{HOME_DIR}/ComfyUI"
NODES_DIR     = f"{COMFY_DIR}/custom_nodes"

# Persistent uv directories (all in /kaggle/working — they survive a restart).
UV_LOCAL_DIR  = f"{HOME_DIR}/bin"        # the uv binary itself (UV_INSTALL_DIR)
UV_PYTHON_DIR = f"{HOME_DIR}/uv-python"  # base CPython managed by uv
UV_CACHE_DIR  = f"{HOME_DIR}/uv-cache"   # wheel cache (torch isn't downloaded again)

PYTHON_VERSION = "3.12"                   # interpreter version in the venv

UV_INSTALL_URL = "https://astral.sh/uv/install.sh"


# ----------------------------------------------------------------------
# Unified output style (previously duplicated in every file).
# ----------------------------------------------------------------------
def log(msg):   print(f"\n\033[92m✅ {msg}\033[0m", flush=True)
def warn(msg):  print(f"\n\033[93m⚠️  {msg}\033[0m", flush=True)
def step(msg):  print(f"\n\033[96m=== {msg} ===\033[0m", flush=True)


def run(cmd, check=True, **kwargs):
    """Prints and runs the command. Fails on error by default."""
    if isinstance(cmd, str):
        printable = cmd
        kwargs.setdefault("shell", True)
    else:
        printable = " ".join(cmd)
        kwargs.setdefault("shell", False)
    print(f"$ {printable}", flush=True)
    return subprocess.run(cmd, check=check, **kwargs)


# ----------------------------------------------------------------------
# Setting up the uv environment. Lightweight and safe on import — it's called
# automatically at the end of the module so any importing script immediately
# gets the right PATH and uv env variables.
# ----------------------------------------------------------------------
def setup_env():
    """Prepares the uv environment: persistent directories + uv in PATH.

    No heavy work (downloads nothing) — can be called any number of times.
    """
    # The uv cache and venv are on different filesystems on Kaggle — hardlinks don't work, uv complains.
    # copy mode removes the warning and the pointless attempts to link.
    os.environ.setdefault("UV_LINK_MODE", "copy")
    # uv asks no interactive questions (nobody to answer in a notebook).
    os.environ.setdefault("UV_NO_PROMPT", "1")
    # Base CPython and cache — into the persistent /kaggle/working directories.
    os.environ.setdefault("UV_PYTHON_INSTALL_DIR", UV_PYTHON_DIR)
    os.environ.setdefault("UV_CACHE_DIR", UV_CACHE_DIR)
    # Use only the uv-managed python (not the system one from ~, which will vanish).
    os.environ.setdefault("UV_PYTHON_PREFERENCE", "only-managed")

    # Create the directories in advance (tolerant to errors — for local import outside Kaggle).
    for d in (UV_LOCAL_DIR, UV_CACHE_DIR):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass

    # Persistent directory with uv — to the front of PATH (it could drop out after a restart).
    # This is exactly what start.py was missing: its `uv pip install` failed after a restart.
    if os.path.isdir(UV_LOCAL_DIR) and UV_LOCAL_DIR not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = UV_LOCAL_DIR + os.pathsep + os.environ.get("PATH", "")


# ----------------------------------------------------------------------
# Installing uv. Idempotent: installs only if it's missing, and repairs +x.
# ----------------------------------------------------------------------
def ensure_uv():
    """Ensures a working uv in the persistent directory.

    We use the standalone installer (curl), NOT pip — because:
      1) the system Python on Kaggle is 'externally managed' (PEP 668), pip fails;
      2) pip puts uv in ~/.local/bin — NOT persistent, it vanishes after a restart.

    The installer puts the binary into UV_INSTALL_DIR=/kaggle/working/bin (persistent).
    """
    setup_env()

    # Already in PATH and working — exit.
    if shutil.which("uv"):
        log("uv is already installed (skipping)")
        return

    # The binary is on disk but lost +x after a Kaggle restart — repair it cheaply.
    uv_bin = os.path.join(UV_LOCAL_DIR, "uv")
    if os.path.exists(uv_bin):
        warn("uv found but without the +x bit (Kaggle restart removed it) — restoring +x")
        try:
            os.chmod(uv_bin, 0o755)
        except OSError:
            pass
        os.environ["PATH"] = UV_LOCAL_DIR + os.pathsep + os.environ.get("PATH", "")
        if shutil.which("uv"):
            log("uv repaired by restoring +x")
            return

    step("Installing uv (standalone → /kaggle/working/bin)")
    os.makedirs(UV_LOCAL_DIR, exist_ok=True)
    installer = os.path.join(UV_LOCAL_DIR, "uv-install.sh")
    run(["curl", "-LsSf", UV_INSTALL_URL, "-o", installer])
    # KEY FIX: the directory is set by the UV_INSTALL_DIR variable, NOT by the
    # --bin-dir flag (which the installer doesn't have). UV_NO_MODIFY_PATH=1 — don't touch
    # shell profiles (we don't need that, we adjust PATH ourselves via setup_env).
    env = dict(os.environ)
    env["UV_INSTALL_DIR"] = UV_LOCAL_DIR
    env["UV_NO_MODIFY_PATH"] = "1"
    run(["sh", installer], env=env)

    os.environ["PATH"] = UV_LOCAL_DIR + os.pathsep + os.environ.get("PATH", "")
    if not shutil.which("uv"):
        raise RuntimeError("Failed to install uv — check the log above")
    log("uv installed into the persistent directory /kaggle/working/bin")


# ----------------------------------------------------------------------
# Checking and repairing the venv.
# ----------------------------------------------------------------------
def venv_python_ok():
    """The venv is considered working only if its python ACTUALLY runs.

    /kaggle/working/venv survives a session restart, but the +x bit on
    the interpreter and the base CPython is lost → the symlink is intact but not executable.
    So we check by actually running it, not by os.path.exists.
    """
    if not os.path.exists(VENV_PYTHON):
        return False
    try:
        subprocess.run([VENV_PYTHON, "-c", "pass"],
                       check=True, capture_output=True, timeout=30)
        return True
    except subprocess.TimeoutExpired:
        return False
    except (subprocess.SubprocessError, OSError) as exc:
        # Catch stderr if the binary exists but crashes (libc, kernel, ...)
        try:
            err = subprocess.run(
                [VENV_PYTHON, "-c", "pass"],
                capture_output=True, timeout=15
            )
            detail = (err.stderr or b"").decode("utf-8", errors="replace")[:500]
        except Exception as e2:
            detail = str(e2)[:500]
        warn(f"venv python exists but does NOT run: {detail}")
        return False


def diagnose_venv():
    """Explains in detail WHY the venv doesn't run (for the log after a restart)."""
    p = VENV_PYTHON
    if not os.path.lexists(p):
        return "venv/bin/python is MISSING (the venv folder was not created or was deleted)"
    if os.path.islink(p):
        target = os.path.realpath(p)
        if not os.path.exists(target):
            return (f"venv/bin/python is a BROKEN SYMLINK to {os.readlink(p)} "
                    f"(the base CPython did not survive the session restart)")
        if not os.access(target, os.X_OK):
            return (f"base CPython exists ({target}), but WITHOUT the +x bit "
                    f"(Kaggle restart removed the execute permission)")
    elif not os.access(p, os.X_OK):
        return "venv/bin/python exists, but WITHOUT the +x bit (restart removed execute permission)"
    return "python is in place and executable, but crashes on launch (see the error below)"


def repair_venv_perms():
    """Cheaply repairs the most common post-restart breakage: a lost +x bit.

    Returns True if the venv works after the repair. Doesn't recreate the venv and
    doesn't touch torch — saves minutes on every start.
    """
    candidates = []
    if os.path.lexists(VENV_PYTHON):
        candidates.append(VENV_PYTHON)
        real = os.path.realpath(VENV_PYTHON)
        if real != VENV_PYTHON:
            candidates.append(real)
    # The uv binary in the persistent directory also loses +x after a restart.
    uv_bin = os.path.join(UV_LOCAL_DIR, "uv")
    if os.path.exists(uv_bin):
        candidates.append(uv_bin)
    # All executable pythons in the persistent uv-CPython directory.
    if os.path.isdir(UV_PYTHON_DIR):
        for root, _dirs, files in os.walk(UV_PYTHON_DIR):
            for f in files:
                if f == "python3" or f.startswith("python3."):
                    candidates.append(os.path.join(root, f))
    fixed = False
    for c in candidates:
        try:
            if os.path.exists(c):
                os.chmod(c, 0o755)
                fixed = True
        except OSError:
            pass
    if fixed:
        warn("Restored the +x bit on the venv/uv-python interpreter (it was lost after a restart)")
    return venv_python_ok()


def repair_base_python_via_uv():
    """If the base CPython is broken (libc/kernel), removes the old one and installs a fresh one.

    IMPORTANT: this function does NOT repair the venv — the old venv points to the old
    binary (a different path). It only prepares a WORKING base CPython,
    so that the next `uv venv --clear` creates the venv with the new CPython.
    Packages will be reinstalled from the uv cache (fast, torch is already downloaded).

    Returns:
      True  — base CPython reinstalled, the venv can be created again;
      False — uv couldn't install CPython (uv needs to be reinstalled).
    """
    # 1. Remove the old CPython — uv will realize it must install a fresh one
    #    (without this uv says "already installed" and skips the install).
    if os.path.isdir(UV_PYTHON_DIR):
        warn(f"Removing the old base CPython: {UV_PYTHON_DIR}")
        shutil.rmtree(UV_PYTHON_DIR, ignore_errors=True)

    # 2. Make sure uv is in PATH (it could have vanished after a restart).
    ensure_uv()

    # 3. Install a fresh CPython for the current Kaggle kernel.
    warn("Installing a fresh base CPython via uv python install...")
    result = run(["uv", "python", "install", PYTHON_VERSION], check=False)
    if result.returncode != 0:
        warn(f"uv python install failed (code {result.returncode}) — "
             f"a full reinstall is needed")
        return False

    # 4. Check that the fresh python works (just in case).
    #    Look for any python3.12 in UV_PYTHON_DIR (uv may have installed a new one).
    fresh_python = None
    if os.path.isdir(UV_PYTHON_DIR):
        for root, _dirs, files in os.walk(UV_PYTHON_DIR):
            for f in files:
                if f.startswith("python3.12"):
                    fp = os.path.join(root, f)
                    try:
                        subprocess.run([fp, "-c", "pass"],
                                       check=True, capture_output=True, timeout=15)
                        fresh_python = fp
                        break
                    except (subprocess.SubprocessError, OSError):
                        continue
            if fresh_python:
                break

    if fresh_python:
        warn(f"Fresh CPython works: {fresh_python}. "
             f"A new venv is now needed (it will be created automatically).")
        return True

    warn("Could not find a working CPython after uv python install")
    return False


def ensure_venv():
    """Ensures a working venv. Idempotent and as cheap as possible.

    Logic in order of increasing cost:
      1) the venv already works                    -> do nothing;
      2) the folder exists but is broken -> repair +x          -> don't touch torch;
      3) +x didn't help -> reinstall CPython via uv
         (preparing to recreate the venv, packages from the uv cache);
      4) everything is bad / no venv -> recreate the venv   -> uv venv (+seed).

    Returns:
      True  — the venv already worked (nothing was done);
      False — the venv was repaired/recreated (torch and packages may be gone).
    """
    step("Checking/creating the venv")
    if venv_python_ok():
        log(f"venv already exists and works: {VENV_DIR} (recreation skipped)")
        return True

    if os.path.exists(VENV_DIR):
        warn(f"venv found but not working. Reason: {diagnose_venv()}")
        # Stage 2: cheaply repair +x (a common breakage after a Kaggle restart).
        if repair_venv_perms():
            log(f"venv repaired by restoring +x — recreation and reinstall of "
                f"torch NOT needed: {VENV_DIR}")
            return False
        # Stage 3: +x didn't help — perhaps the Kaggle kernel was updated and the old
        # CPython is incompatible with libc. Remove it and install a fresh one.
        warn(f"+x didn't help — trying to reinstall the base CPython: {VENV_DIR}")
        repair_base_python_via_uv()
        # NB: repair_base_python_via_uv does NOT repair the venv (the old symlink
        # points to the deleted CPython). It only prepares a fresh CPython
        # for the next step. Continue with recreating the venv.

    ensure_uv()  # uv is needed for recreation
    # --seed puts pip/setuptools inside the venv — some nodes need it.
    # --clear silently overwrites an existing folder (without asking "clear?").
    run(["uv", "venv", VENV_DIR, "--python", PYTHON_VERSION, "--seed", "--clear"])
    if not venv_python_ok():
        raise RuntimeError("venv created, but python doesn't run — see the log above")
    log(f"venv created on Python {PYTHON_VERSION}: {VENV_DIR}")
    return False


def torch_cuda_ok():
    """Checks that torch is installed in the venv and sees CUDA.

    Used after recreating the venv or after an interrupted install,
    so that we don't skip a reinstall if torch is broken/missing.
    """
    if not venv_python_ok():
        return False
    try:
        subprocess.run(
            [VENV_PYTHON, "-c", "import torch; assert torch.cuda.is_available()"],
            check=True, capture_output=True, timeout=120)
        return True
    except (subprocess.SubprocessError, OSError):
        return False


def install_python():
    """Ensures a working Python: uv in PATH + venv (created/repaired/recreated).

    Single entry point for all three scripts (instal_comfyui.py,
    instal_castom_node.py, start.py). Internally calls:
       1. ensure_uv()   — installs the uv binary (if missing / broken),
       2. ensure_venv() — checks the venv, repairs +x, reinstalls
                          CPython, recreates the venv if needed.

    Idempotent and as cheap as possible: if everything already works — does nothing.

    Returns:
      True  — all components already worked (nothing was done);
      False — repair/recreation was performed (packages may be gone).
    """
    ensure_uv()
    return ensure_venv()


def uv_pip_install(*packages, extra_args=None):
    """uv pip install into our venv (faster than regular pip)."""
    cmd = ["uv", "pip", "install", "--python", VENV_PYTHON]
    if extra_args:
        cmd += list(extra_args)
    cmd += list(packages)
    run(cmd)


# Set up the environment right at import — any script that imported the
# module gets the correct PATH and uv env variables without extra calls.
setup_env()
