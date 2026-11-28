# ☁️ Kaggle Cloud — ComfyUI on free 2× Tesla T4

> A **[THE ANGEL AI](https://vk.com/theangel_lab)** project — we run heavy
> generative **ComfyUI** pipelines (Flux2 GGUF, LTX 2.3 Video, TTS) right in a
> free Kaggle notebook on **two Tesla T4s**, with no local GPU and no
> cloud bill.

[![Support the project](https://img.shields.io/badge/💖_Support-Boosty-f15f2c?style=for-the-badge)](https://boosty.to/the_angel/donate)
[![VKontakte](https://img.shields.io/badge/Community-VKontakte-0077FF?style=for-the-badge&logo=vk)](https://vk.com/theangel_lab)

---

## 🎯 What this is and why

Kaggle gives you **2× Tesla T4 (16 GB each) for 30 hours a week** for free — enough
to run Flux2, video pipelines and TTS. But "bare" Kaggle is painful:

- ❌ the environment is lost after every session restart
- ❌ binaries lose the execute bit (`+x`) — the files are there, but they don't work
- ❌ when Kaggle updates its kernel, the old Python is incompatible with the new libc
- ❌ multi-GPU (2× T4) conflicts without the right setup
- ❌ after 40 minutes of inactivity Kaggle puts the session to sleep

**This repository turns launching into one line and fixes all of this automatically.**

---

## 📂 Structure

```
Kaggle_Workspace_FreeGPU/
├─ README.md                  # this file
├─ instal/                    # ☕ core: install and launch scripts
│  ├─ instal_comfyui.py       #   STEP 1: uv + venv + torch cu130 + ComfyUI
│  ├─ instal_castom_node.py   #   STEP 2: custom nodes + models
│  ├─ start.py                #   STEP 3: launch + tunnel + panel + keep-alive
│  └─ kaggle_env.py           #   engine: paths, uv, venv repair, diagnostics
├─ Notebook/                  # 📓 ready-made notebooks to import into Kaggle
│  ├─ confyui-main.ipynb
│  └─ gemma_kaggle_server.ipynb
├─ workflows/                 # 🎨 ComfyUI workflows (drag-n-drop import)
│  ├─ Flux2dev32b_GGUF.json
│  ├─ Flux2dev32b_GGUF v2 API.json
│  └─ LTX_Director-V2-Beta.json
├─ docs-site/                 # 🌐 documentation site (GitHub Pages)
└─ _kaggle_tests/             # 🧪 tests to run on Kaggle
```

---

## 🚀 Quick start

Open a Kaggle notebook, turn on **GPU T4 ×2** and internet, and run in order:

```python
# 0. Get the scripts (first time — clone, afterwards — pull)
!git clone https://github.com/rlna4e/Kaggle_Workspace_FreeGPU.git || \
 git -C Kaggle_Workspace_FreeGPU pull

# 1. ComfyUI + Manager
!python Kaggle_Workspace_FreeGPU/instal/instal_comfyui.py

# 2. Custom nodes + models
!python Kaggle_Workspace_FreeGPU/instal/instal_castom_node.py

# 3. Launch + Cloudflare tunnel + control panel
%run Kaggle_Workspace_FreeGPU/instal/start.py
```

> 💡 **You can do it in one line.** `start.py` checks the environment itself, installs
> whatever is missing and launches everything. For a cold start, `%run .../instal/start.py` is enough.

After step 3, buttons appear under the cell:

| Button | What it does |
|--------|-----------|
| 🔗 **Open ComfyUI** | Public Cloudflare link (new on every launch) |
| 🛑 **Stop** | Shuts down ComfyUI and the tunnel without restarting the kernel |
| 🔄 **Restart** | Brings ComfyUI up again (new URL) |

---

## 🏗️ Architecture: three steps

| Step | File | What it installs / does | Run |
|-----|------|---------------------|--------|
| 1 | `instal_comfyui.py` | uv + venv (Python 3.12) + torch cu130 + ComfyUI + Manager + common packages | `!python instal/instal_comfyui.py` |
| 2 | `instal_castom_node.py` | 8 custom nodes from the list + model symlinks from `/kaggle/input` + auto-injection of SageAttention-T4 into workflows | `!python instal/instal_castom_node.py` |
| 3 | `start.py` | environment check/repair → build SageAttention-SM75 + node symlink → ComfyUI → Cloudflare tunnel → button panel → keep-alive | `%run instal/start.py` |
| — | `kaggle_env.py` | **the core of the system**: paths, uv, venv creation/repair/diagnostics, `install_python()` | imported by all |

---

## 🛡️ Self-healing: how the environment repairs itself

**The problem.** When a session restarts, Kaggle:
1. 🧨 **Resets the `+x` bit** — the files are in place, but they don't execute
2. 🧨 **Updates the OS kernel** — the old CPython (compiled for a different libc)
   crashes on launch. The file exists, but it can't be run.

**How it's fixed (3 levels, in order of increasing cost):**

```
venv broken?
 ├─ 🔧 Level 1 — restore +x (a second)
 │   If venv/bin/python and the base CPython simply lost the execute bit —
 │   chmod 755 fixes everything in milliseconds. We don't touch torch.
 │
 ├─ 🔧 Level 2 — reinstall the base CPython (10-30 sec)
 │   If +x didn't help — the Kaggle kernel was updated. The old CPython
 │   is incompatible with the new libc → we delete it and install a fresh one via uv.
 │   The packages in the venv are still alive (but the symlink is broken, so the venv still doesn't work).
 │
 └─ 🔧 Level 3 — recreate the venv + torch (from cache — fast)
     The old venv is deleted and a new one is created on the fresh CPython.
     Torch and the packages are reinstalled from the uv cache — not downloaded again.
     After that start.py automatically reinstalls the nodes' dependencies.
```

<details>
<summary><b>🔬 Technically: how it works</b></summary>

```python
def install_python():
    """Single entry point: uv + venv (created/repaired/recreated)
       Returns: True if everything already worked, False if a repair happened
    """
    ensure_uv()
    return ensure_venv()

def venv_python_ok():
    """Check by actually running it, not by os.path.exists"""
    subprocess.run([VENV_PYTHON, "-c", "pass"],
                   check=True, capture_output=True, timeout=30)

def repair_venv_perms():
    """Level 1: quickly fixes +x on everything executable"""
    candidates = [venv/bin/python, the real CPython, uv, python3*]
    for c in candidates: os.chmod(c, 0o755)

def repair_base_python_via_uv():
    """Level 2: CPython is incompatible with the kernel — reinstall"""
    shutil.rmtree(UV_PYTHON_DIR)
    run(["uv", "python", "install", "3.12"])

def ensure_venv():
    """Level 3: uv venv --clear (packages from cache), returns a flag"""
    if venv_python_ok(): return True   # all ok
    if repair_venv_perms(): return False  # +x fixed it
    repair_base_python_via_uv()
    run(["uv", "venv", ... "--clear"])
    return False  # was recreated — torch may be gone
```
</details>

### 🩺 Diagnostics: why it broke

If the venv doesn't work, the script **tells you the exact reason** in the log:

| Symptom | Diagnosis | What the script will do |
|---------|---------|-------------------|
| `No such file or directory` | Broken symlink — `venv/bin/python` leads nowhere | Recreate the venv |
| `Permission denied` | The `+x` bit was lost | chmod 755 (a second) |
| `version GLIBC_2.38 not found` | The Kaggle kernel was updated, the old CPython is incompatible | `uv python install` (fresh CPython) |
| `FATAL: kernel too old` | The OS kernel is newer than the one the CPython was built for | Same — reinstall CPython |

---

## 🔒 Protection against Kaggle going to sleep

**The problem.** After ~40 minutes of inactivity Kaggle shows *"Are you still there?"*
and may stop the session, especially if the tab is minimized.

**How we solved it:**

```
2 independent keep-alive layers, working in parallel:

┌─────────────────────────────────────────────────────┐
│ 🖥️  Layer 1: Heartbeat widget (every 30 sec)         │
│    Updates an HTML line in the control panel.         │
│    Creates kernel → browser traffic — Kaggle sees     │
│    activity and leaves the session alone.             │
│    Lives as long as the tab is open.                  │
├─────────────────────────────────────────────────────┤
│ 📢  Layer 2: Stdout pulse (every 5 minutes)          │
│    Writes 💓 [14:32:01] ComfyUI is active... straight │
│    to the cell's stdout via print(flush=True).        │
│    Guaranteed to send data to the Kaggle server       │
│    even if the tab is minimized — doesn't depend on   │
│    the browser. Prevents "Are you still there?".      │
└─────────────────────────────────────────────────────┘
```

<details>
<summary><b>🔬 Technically: two threads in start.py</b></summary>

```python
def launch(self):
    Thread(target=self._heartbeat_loop, daemon=True).start()    # widget, 30s
    Thread(target=self._stdout_keep_alive, daemon=True).start() # stdout, 5 min
    Thread(target=self._startup, daemon=True).start()
    self._keep_alive()  # the cell's main loop (keeps the kernel active)

def _stdout_keep_alive(self):
    print("🔒 [PROTECTION] Kaggle protection system activated!", flush=True)
    while not self.stopped:
        time.sleep(300)
        now = datetime.now().strftime("%H:%M:%S")
        print(f"💓 [{now}] ComfyUI is active, waiting for a request...", flush=True)
```
</details>

---

## ⚡ What's optimized for speed on the T4

| Optimization | Why |
|-------------|-------|
| **uv instead of pip** | Parallel package installation, torch many times faster |
| **torch cu130** | CUDA 13.0 — the Kaggle 580.x driver supports it; on cu128 there was a warning and a slow path |
| **SageAttention-SM75** 🆕 | A **custom CUDA kernel** for the T4 (Turing): INT8 QK + FP16 PV + FP32 accum. Up to **2.5×** attention speed on long contexts. Works as a ComfyUI custom node (`SageAttention-T4 Apply`) — via `add_object_patch()`, with no global monkey-patching and no launch flags |
| **No xformers** | Incompatible with the T4 (sm_75). It used to fall back to `--use-pytorch-cross-attention`, now it falls back to `--use-split-cross-attention` |
| **ComfyUI-MultiGPU** | DisTorch2 instead of the old ComfyBootlegOffload hack (they conflicted) |
| **No tensorflow / old pins** | They pull in their own CUDA versions and break modern nodes |
| **smart-memory enabled** | The model is cached in VRAM between generations |
| **uv cache in /kaggle/working** | Wheels (torch and others) survive a restart — reinstalled from cache, not from the network |

---

## 🧠 SageAttention-SM75 — faster attention on the T4

> A **custom CUDA kernel** for the Turing architecture (sm_75) — INT8 tensor cores
> for QK⊤ + FP16 for PV + FP32 accumulation. Works on the T4, RTX 2080, Quadro RTX.

The kernel lives in the fork **[THE-ANGEL-AI/SageAttention-SM75-path](https://github.com/THE-ANGEL-AI/SageAttention-SM75-path)**. On startup `start.py`:
1. Clones/updates the fork
2. Builds the CUDA extension via `pip install -e .`
3. Creates a **symlink** in `custom_nodes/SageAttention-T4` — ComfyUI sees the node
4. **Auto-injects** the `SageAttention-T4 Apply` node into saved workflows

All of this happens **automatically** on every launch. If the build fails — fallback to `--use-split-cross-attention`.

### 📊 Speed gain

| Context length | Attention speedup | End-to-end (video) |
|----------------|--------------------|--------------------|
| 2K | ~1.3× | +10-15% |
| 8K | ~1.8× | +30-40% |
| 16K | ~2.5× | +60-75% |

### 🔌 ComfyUI Custom Node

After installation, a **🧠 SageAttention-T4** category with two nodes appears in the node menu:

| Node | Purpose |
|------|-----------|
| **SageAttention-T4 Apply** | Insert between the model loader and the sampler. Parameters: `smooth_k` (on/off), `enable` (on/off) |
| **SageAttention-T4 Remove** | Removes the patch, restores the original attention |

The node uses `model.add_object_patch()` — the patch applies **only to this model**, without breaking other parts of the workflow. Workflow files in `ComfyUI/user/default/workflows/` automatically get the node on launch.

---

## 🖥️ Multi-GPU (2× T4)

In the graph, use the **ComfyUI-MultiGPU** nodes (DisTorch2):
- `UnetLoaderGGUFAdvancedDisTorch2MultiGPU` — for Flux2-GGUF
- `*CLIPLoaderGGUFDisTorch2MultiGPU` — for the text encoder

They distribute layers between `cuda:0`, `cuda:1` and the CPU. For two T4s it's convenient to start
with Virtual VRAM mode or a ratio (0.6 / 0.4 between the cards).

---

## 📦 Models

Symlinks from `/kaggle/input` → ComfyUI folders. Configured in `instal_castom_node.py` (the `SYMLINKS` list).

### Flux2 Dev (GGUF)

| File | Purpose |
|------|-----------|
| `flux2-dev-Q4_0.gguf` | Main model (diffusion) |
| `mistral_3_small_flux2_fp8.safetensors` | Text encoder (CLIP) |
| `flux2-vae.safetensors` | VAE |

### LTX 2.3 Video

| File | Purpose |
|------|-----------|
| `ltx-2.3-22b-distilled-1.1-Q6_K.gguf` | Main model |
| `gemma-3-12b-it-heretic-fp4-comfy.safetensors` | Text encoder |
| `ltx-2.3_text_projection_bf16.safetensors` | Text projection |
| `LTX23_video_vae_bf16.safetensors` | Video VAE |
| `LTX23_audio_vae_bf16.safetensors` | Audio VAE |
| `taeltx2_3.safetensors` | VAE |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | Upscaler |
| `LTX-2.3-22b-AV-LoRA-talking-head-v1.safetensors` | LoRA (talking head) |
| `LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors` | LoRA |
| `ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors` | LoRA |

---

## 🧩 Custom nodes

Installed automatically in step 2. The list is the `CUSTOM_NODES` dictionary in `instal_castom_node.py`.

| Node | Purpose |
|------|-----------|
| **ComfyUI-Crystools** | GPU, temperature and VRAM monitoring |
| **ComfyUI-GGUF** | Loading GGUF models (Flux2, LTX) |
| **ComfyUI-Logic** | Logic operators in the graph |
| **comfy-image-saver** | Saving images with metadata |
| **ComfyUI-MultiGPU** | Multi-GPU (DisTorch2) for 2× T4 |
| **ComfyUI-KJNodes** | Utilities: masks, latents, pipelines |
| **ComfyUI_FL-CosyVoice3** | TTS — speech synthesis and cloning |
| **WhatDreamsCost-ComfyUI** | LTX 2.3 Director (timeline-based video orchestrator) |
| **SageAttention-T4** 🆕 | Custom node — INT8 attention via `add_object_patch()`. Installed by `start.py` from [THE-ANGEL-AI/SageAttention-SM75-path](https://github.com/THE-ANGEL-AI/SageAttention-SM75-path) |
| **ComfyUI-Manager** | Node manager (installed in step 1) |

---

## 🔧 Customizing it your way

| What you want to do | Where to go |
|--------------------|-----------|
| ➕ Add a node | `CUSTOM_NODES` in `instal_castom_node.py` |
| ➕ Add a model | `SYMLINKS` in `instal_castom_node.py` |
| 📦 A common pip package | `install_common_extras()` in `instal_comfyui.py` |
| 🧠 SageAttention (build/node) | `_install_sage_attention()` in `start.py` — change the fork URL or the compile flags |
| 🚀 ComfyUI launch flags | `_start_comfy()` in `start.py` |
| 🔄 The keep-alive pulse frequency | `_stdout_keep_alive()` in `start.py` (currently 300 sec) |

> 🔄 **Auto-update.** On startup `start.py` runs `git pull --ff-only` —
> script edits reach Kaggle on their own.

---

## 🌐 Landing page / GitHub Pages

The project's React site (Vite + React 19 + TypeScript + Framer Motion) lives
in the **[`site`](https://github.com/THE-ANGEL-AI/Kaggle_Workspace_FreeGPU/tree/site) branch**
of the original repository. The `main` branch contains only scripts — no heavy site code.
Deployed via GitHub Actions.

---

## 💖 Support the project

The project is developed by **THE ANGEL AI** and stays free. If it
saved you money on cloud or GPU — support its development:

### 👉 **[Support on Boosty](https://boosty.to/the_angel/donate)**

## 🌐 Community

Questions, guides, announcements and help getting started — in our group:

### 👉 **[THE ANGEL AI — VKontakte](https://vk.com/theangel_lab)**

---

<p align="center"><b>THE ANGEL AI</b> · made with ❤️ for those without their own GPU</p>
