# Dipolar E8 LLM (`v1.3.0`) — LUT-Free Dense $`E_8`$ + `FWHT-64` GPU-Resident LLM Engine & OpenAI Server (Vulkan 1.1+ · Apple Metal · Android APK · CUDA · WebGPU)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25101766.svg)](https://doi.org/10.5281/zenodo.25101766)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Lean 4](https://img.shields.io/badge/Lean_4-v4.36.0_·_39_Declarations_(38_Theorems_%2B_1_Lemma)_·_0_sorry-16a34a.svg)](lean_project/DipolarLLMKernels/)
[![Vulkan 1.1+ & Metal](https://img.shields.io/badge/Backends-Vulkan_1.1%2B_%7C_Apple_Metal_%7C_Android_APK_%7C_OpenAI_API-dc2626.svg)](shaders/)
[![1-Submit GPU-Resident](https://img.shields.io/badge/1--Submit_GPU--Resident-214–393_tok%2Fs_RTX_%7C_59.1_tok%2Fs_Apple_M1_%7C_24–84_tok%2Fs_AMD_iGPU_%7C_0_NaN-7c3aed.svg)](engine/dipolar_e8_gpu_resident.hpp)

**End-to-end LUT-free Dense $`E_8`$ + `FWHT-64` lattice LLM inference & zero-dependency OpenAI-compatible HTTP server (`dipolar-llm serve` for OpenCode · Continue · Cline · Open WebUI; `3.625 / 4.625 bpw` production, `0 B LUT`, `0 NaN`, FP16 GPU KV-cache up to `16K` ctx, FP16 host embeddings, Top-256 GPU temperature/top-p sampling, and Qwen `<tool_call>` parsing). Runs via a 1-Submit/Token GPU-resident engine across NVIDIA RTX (`214–393 tok/s`), native Apple Silicon Metal on a fanless MacBook Air M1 (`59.05 tok/s` decode / `70.9 tok/s` prefill, `0 NaN`, zero Vulkan/MoltenVK), integrated 2-CU AMD Radeon iGPU (`23.99–83.9 tok/s`), and a native `≈1.5 MB` Android ARM64 APK (`7.74 tok/s` on Snapdragon 680 / Adreno 610, `0 NaN`). On `Qwen2.5-0.5B-Instruct` (`2,257` tokens / `2,252` evaluated predictions, zero calibration data), `E8 + FWHT-64` (`4.625 bpw`, `0 B LUT`) achieves `PPL = 24.14` — beating real mainline `llama.cpp Q4_0 --pure` (`24.79`, `-2.6%`) and `llama.cpp IQ3_XXS` (`25.42`, `-5.0%`), backed by 39 Lean 4 declarations (`38 theorems + 1 lemma`, `0 sorry`) compiled in CI.**

> **What Is New — and What Is Not:**
> - **Classical foundations (not claimed as new math):** The $`O(8)`$ table-free decoder is Conway–Sloane (1982); Hadamard incoherence rotation (`FWHT-64`) follows Walsh–Hadamard / QuIP# principles; the branchless `RMSNorm`/`AdamW` stabilizer is smooth Tikhonov regularization.
> - **What this repository contributes:** (1) portable `0 B LUT` 64-weight SoA superblock GPU engineering across Vulkan 1.1+ (1-submit/token GPU-resident + `≈1.4 MB` Android APK) / Apple Metal / CUDA / WGSL with `FWHT-64` (`-3.6%` speed cost on legacy engine: `20.49` vs `21.25 tok/s`), (2) 35 machine-checked Lean 4 declarations compiled in CI (`BitVec 32`, `FWHT-8` orthogonality/involution/RHT inner-product invariance, `0 NaN` analysis) + `--selftest` on Vulkan/Resident/Metal binaries, and (3) a reproducible empirical map against **real mainline `llama.cpp`** ([`scripts/run_llamacpp_baseline.ps1`](scripts/run_llamacpp_baseline.ps1)): **`E8 + FWHT-64` (`4.625 bpw`) beats real `llama.cpp Q4_0 --pure` (`-2.6%`) and `IQ3_XXS` (`-5.0%`) with `0 B LUT`, while `llama.cpp`'s mixed-precision `Q4_K_M` (`21.69`, `379.4 MB`) still leads and pure data-free 2-bit (`2.625 bpw`) still collapses on 0.5B models**.
> - **Provenance & Self-Audit:** [`benchmarks/results/index.json`](benchmarks/results/index.json) · [`benchmarks/results/qwen25_llamacpp_external_ppl.csv`](benchmarks/results/qwen25_llamacpp_external_ppl.csv) · [`REPRODUCE.md`](REPRODUCE.md) · [`docs/THREATS_TO_VALIDITY.md`](docs/THREATS_TO_VALIDITY.md) · **[Device Compatibility Calculator](demo/can_my_device_run_this_llm.html)**.

![Live End-to-End Vulkan 1.4 Dense E8 Chat on Integrated AMD Radeon iGPU](figures/animations/05_live_amd_igpu_e8_chat.gif)

---

## Quickstart — Install & Run (Choose Your OS)

### Step 1 — Install (Pick Your Operating System)

#### Option A: Windows (AMD Ryzen iGPU · NVIDIA RTX · Intel Arc)
*Prerequisites: [LunarG Vulkan SDK](https://vulkan.lunarg.com/), `g++` or `clang++` (MSYS2/LLVM), Python 3.9+, and [Ollama](https://ollama.com/).*
```powershell
git clone https://github.com/airoman/dipolar-e8-llm.git
cd dipolar-e8-llm
pip install -e .
ollama pull qwen2.5:0.5b-instruct-q8_0   # 531 MB pure Q8_0 model for live chat & PPL
```

#### Option B: Linux (AMD Ryzen iGPU · NVIDIA RTX · Intel Arc)
*Prerequisites: Vulkan headers, C++20 compiler, Python 3.9+, and [Ollama](https://ollama.com/).*
```bash
sudo apt install -y libvulkan-dev vulkan-tools g++ python3-pip
git clone https://github.com/airoman/dipolar-e8-llm.git
cd dipolar-e8-llm
pip install -e .
ollama pull qwen2.5:0.5b-instruct-q8_0
```

#### Option C: macOS Apple Silicon (Mac Mini / MacBook Air M1 · M2 · M3 · M4 — Native Metal, Zero Vulkan Required)
*Prerequisites: Xcode Command Line Tools (`xcode-select --install`), Python 3.9+, and [Ollama](https://ollama.com/).*
```bash
git clone https://github.com/airoman/dipolar-e8-llm.git
cd dipolar-e8-llm
pip install -e .
ollama pull qwen2.5:0.5b-instruct-q8_0

# 1. Live multi-turn interactive native Apple Silicon Metal chat (persistent GPU KV-cache, /reset to clear):
dipolar-llm chat --bits 4 --interactive

# 2. Single-shot native Apple Silicon Metal prompt (FWHT-64 + 0 B LUT, zero-copy Unified Memory):
dipolar-llm chat --bits 4 --prompt "Explain how Apple Silicon unified memory runs local LLMs."

# 3. Batched Metal GEMV bandwidth benchmark (4096^2 & 16384^2, hardware GPU timestamps, Physical GB/s):
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
    engine/bench_metal_macmini.mm -o bench_metal_macmini
./bench_metal_macmini shaders/dipolar_e8_dense_gemv.metal
```

#### Option D: Android (Native `≈1.4 MB` APK or Zero-Root Termux — Snapdragon Adreno · ARM Mali · Exynos Xclipse)
*Prerequisites: Android 10+ with Vulkan 1.1+ (`arm64-v8a`).*
```bash
# 1. Native 1-Submit/Token GPU-Resident Android Chat APK (recommended, builds in CI):
cd android && ./gradlew assembleDebug --no-daemon
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push qwen2.5-0.5b-instruct-q8_0.gguf /sdcard/Android/data/com.dipolar.e8llm/files/model.gguf

# 2. Zero-Root Termux CLI directly on the phone (also compiles the 1-Submit GPU-Resident engine):
pkg update && pkg install -y git clang vulkan-headers vulkan-loader-android
bash scripts/build_android_termux.sh /path/to/model-q8_0.gguf
```

#### Option E: No GPU / Zero-Install Check (Any PC, Mac, or Phone Browser)
```bash
python python/dipolar_llm_kernels.py   # 5-second pure-Python E8 MSE (-14.65%) & zero-NaN check
```
Or open [`demo/can_my_device_run_this_llm.html`](demo/can_my_device_run_this_llm.html) / [`demo/e8_llm_quantizer_and_rmsnorm_lab.html`](demo/e8_llm_quantizer_and_rmsnorm_lab.html) directly in any browser.

---

### Step 2 — Commands Once Installed

*(You can run `dipolar-llm <cmd>` after `pip install -e .`, or `python dipolar_llm.py <cmd>` without installing.)*

```bash
# [Windows / Linux / macOS] OpenAI-Compatible Local Server (OpenCode · Continue · Cline · Open WebUI):
dipolar-llm serve --bits 4 --ctx 4096 --port 8080                                          # Exposes http://127.0.0.1:8080/v1 (SSE + stop + KV prefix reuse!)
# Note: set --ctx >= expected session length (up to 16384 with FP16 KV-cache; crossing --ctx resets KV-cache cleanly).
# Note: tool_calls parser (<tool_call> + bare JSON) is ready; reliable agentic tool use requires >=1.5B models or grammar constraints.

# [Windows / Linux — Vulkan 1.1+] Live 1-Submit/Token GPU-Resident Dense E8 + FWHT-64 chat on your GPU:
dipolar-llm chat --gpu 0 --bits 4 --interactive --temp 0.3                                 # Multi-turn chat (persistent FP16 GPU KV-cache, /reset to clear)
dipolar-llm chat --gpu 0 --bits 4 --prompt "Explain how Vulkan compute runs local LLMs."   # Single-shot on discrete GPU (RTX / RX)
dipolar-llm chat --gpu 1 --bits 4 --prompt "Explain how Vulkan compute runs local LLMs."   # Single-shot on integrated AMD/Intel iGPU
dipolar-llm chat --gpu 1 --bits 3                                                          # 3.625 bpw (230.0 MB VRAM incl. E8 LM-head)

# [Windows / Linux — Vulkan 1.4] Multi-GPU GEMV benchmark on YOUR local Ollama GGUF model:
dipolar-llm bench-ollama

# [Windows / Linux / macOS] Exact 24-layer full-model Perplexity (FP32 vs E8 vs Q4_0/Q3_0/Q2_0):
dipolar-llm ppl

# [Windows / Linux / macOS — NumPy] 30-layer residual cascade & Softmax KL eval on local Ollama GGUF:
dipolar-llm cascade

# [Windows / Linux / macOS — Lean 4] Verify all 39 Lean 4 declarations (38 theorems + 1 lemma, 0 sorry) & golden packing:
dipolar-llm verify
```

---

## Supported Hardware & Devices (No NVIDIA GPU Required)

Unlike CUDA-only quantizers (`QuIP#`, `QTIP`, `Marlin`, `AWQ`, `ExLlamaV2`), Dipolar Dense $`E_8`$ runs natively across **Vulkan 1.4**, **Apple Metal**, **CUDA**, and **WebGPU** with `0 B LUT`.

| Platform / Chip Family | Example Devices | Backend | Unified / VRAM BW | What Fits & Speed (`3.625` / `4.625 bpw`) | Evidence |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **AMD Ryzen Desktop iGPU (2-CU)** | Ryzen 7000 / 9000 Series Integrated Radeon | **Vulkan 1.4** | `~14 GB/s` FP32 (`90 GB/s` eff) | **`[Measured]`** `Qwen2.5-0.5B` LIVE @ **`21.25 tok/s`** (`197 MB` VRAM, `0 NaN`); `Gemma-4-26B` layers @ **`3.4×–4.0×`** | **`[Measured]`** |
| **NVIDIA GeForce RTX (30 / 40 / 50)** | **RTX 5060 Ti** (measured), RTX 3060–5090 | **Vulkan 1.4 / CUDA** | `288–1,792 GB/s` | **`[Measured]`** `1,256 GB/s` eff on `Gemma-4-26B`; **`34.19 tok/s`** live chat on **RTX 5060 Ti** (`0 NaN`) | **`[Measured]`** |
| **Apple Silicon M1 (8 GB)** | **MacBook Air M1** *(measured)* / Mac Mini M1 | **Apple Metal** (1-Submit `.metal`) | `68 GB/s` peak (**`~43.5 GB/s` phys measured** @ `16k²`, `64%` peak) | **`[Measured Live Chat]`** `Qwen2.5-0.5B` @ **`59.05 tok/s`** decode (`256 tok` in `4.34s`) / **`70.9 tok/s`** prefill (`0 NaN`, zero Vulkan) | **`[Measured M1]`** |
| **Apple Silicon M3 / M4 (16–24 GB)** | Mac Mini M4 16 GB, MacBook Air/Pro M3/M4 | **Apple Metal** (`.metal`) | `100–120 GB/s` | `[Projected]` `Qwen-2.5-14B` (`6.3 GB` @ 3.625) @ `~15–17 tok/s`; `Gemma-4-26B-A4B` @ `~45 tok/s` | `[Projected]` |
| **Apple Silicon M1–M4 Pro / Max / Ultra** | Mac Mini M4 Pro (48–64 GB), Mac Studio | **Apple Metal** (`.metal`) | `200–800 GB/s` | `[Projected]` `Qwen-2.5-32B` (`14.5 GB` @ 3.625) @ `~15–35 tok/s`; `Llama-3-70B` (`31.7 GB`) @ `~7–18 tok/s` | `[Projected]` |
| **AMD Ryzen Mobile & Handheld APUs** | **Radeon 680M / 780M / 890M**, Ryzen AI 9 HX 370, **ROG Ally**, **Legion Go**, **Steam Deck** | **Vulkan 1.4** | `64–120 GB/s` | `[Projected]` `Llama-3-8B` (`3.6 GB` @ 3.625) @ `~17–22 tok/s`; `Gemma-4-26B-A4B` @ `~34 tok/s` | `[Projected]` |
| **AMD Ryzen AI Max (Strix Halo)** | 32–128 GB Unified-Memory Mini-PCs & Laptops | **Vulkan 1.4** | `256 GB/s` | `[Projected]` `Qwen-2.5-32B` @ `~14 tok/s`; `Gemma-4-26B-A4B` @ `~95 tok/s` | `[Projected]` |
| **AMD Discrete GPUs & Intel Arc** | Radeon RX 6600–9070, Core Ultra (Meteor/Lunar Lake), Arc A770 / B580 | **Vulkan 1.4** | `80–960 GB/s` | `[Projected]` Zero-CUDA native Vulkan 1.4 compute (Windows & Linux) | `[Projected]` |
| **Android Phones (Vulkan 1.1+)** | **Snapdragon 680 / Adreno 610** *(measured)*; Adreno 740/830, Mali, Xclipse *(projected)* | **Vulkan 1.1+** (`≈1.4 MB` APK / Termux) | `17–77 GB/s` | **`[Measured 1 Device]`** Honor ALT-LX3 (`Adreno 610`): `SmolLM2-135M` **`7.74 tok/s`** (`74.3 MB`, `0 NaN`); `Qwen2.5-0.5B` **`2.83–3.6 tok/s`** (`272.6 MB`, `0 NaN`) | **`[APK CI + 1 Device]`** |
| **Any Browser (Zero Install)** | Chrome / Edge / Safari (Desktop & Mobile) | **WebGPU (`.wgsl`)** | Device-dependent | Browser-side $`E_8`$ dequantization + interactive HTML labs | WGSL included |

*\*Speeds marked **Measured** are directly timed on our RTX 5060 Ti, 2-CU AMD Radeon iGPU, Apple MacBook Air M1 (`59.05 tok/s` live 1-Submit Metal chat + `64%` peak GEMV + live 3-turn OpenCode `0.32s` KV-reuse), and Honor ALT-LX3 (Snapdragon 680 / Adreno 610); all other rows are memory-bandwidth projections (`tok/s ≈ 0.72 × BW / active_model_bytes`). `4.625 bpw` and `3.625 bpw` with `FWHT-64` are production in `v1.3.0`; `2.625 bpw` remains experimental on 0.5B models without Hessian/iMatrix calibration.*

---

## Live End-to-End Chat & Exact Full-Model Perplexity (`Qwen2.5-0.5B-Instruct`, All 24 Layers)

### Live Autoregressive Chat (`1-Submit/Token GPU-Resident Vulkan 1.1+` & `Native Metal`, `0 B LUT`, `0 NaN`)

| Device | Mode / Runtime | Active Weight VRAM | Prefill | Live Decode Speed | Output Fidelity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA RTX 5060 Ti** | **1-Submit/Tok Dense $`E_8`$ `4.625 bpw` + `FWHT-64`** | **`272.61 MB`** *(incl. E8 LM-head)* | **`129.0 tok/s`** | **`214–325.43 tok/s`** *(214 on 47-tok bursts; 325.43 on 64-tok greedy; 6.7×–9.5× vs v1.0)* | Fluent English (`0 NaN`) |
| **NVIDIA RTX 5060 Ti** | **1-Submit/Tok Dense $`E_8`$ `3.625 bpw` + `FWHT-64`** | **`229.96 MB`** *(incl. E8 LM-head)* | **`122.8 tok/s`** | **`169.68 tok/s`** | Fluent on short prompts; degraded on complex reasoning (`PPL 75`, `0 NaN`) |
| **Apple MacBook Air M1** (8 GB, fanless) | **1-Submit/Tok Native Metal Dense $`E_8`$ `4.625 bpw` + `FWHT-64`** | **`272.61 MiB`** packed E8 GPU (`197.3` layers + `75.1` LM-head) + **`259.6 MiB`** FP16 `tok_embd` host RAM (`≈555 MiB` RSS in `v1.3`) | **`70.9 tok/s`** | **`59.05 tok/s`** *(`256 tok` in `4.34s`, `10.7×` vs legacy Metal)* | **Fluent English, zero Vulkan/MoltenVK (`0 NaN`)** |
| **AMD Radeon iGPU** (2-CU integrated) | **1-Submit/Tok Dense $`E_8`$ `4.625 bpw` + `FWHT-64`** | **`272.61 MB`** *(incl. E8 LM-head)* | **`29.5 tok/s`** | **`23.99 tok/s`** | **Identical greedy output** to RTX 5060 Ti (`0 NaN`) |
| **AMD Radeon iGPU** (2-CU integrated) | **Legacy Dense $`E_8`$ `3.625 bpw` + `FWHT-64`** | **`154.63 MB`** *(legacy, excl. LM-head)* | `16.3 tok/s` | **`16.28 tok/s`** | Fluent on short prompts; degraded on complex reasoning (`PPL 75`, `0 NaN`) |
| **Android Phone — Snapdragon 680 (`Adreno 610`, 2021 budget 4G)** | **Native `≈1.4 MB` Android APK (`android/`, Vulkan 1.1+, 1-Submit/Tok)** | **`74.3 MB`** (`SmolLM2-135M`) / **`272.6 MB`** (`Qwen2.5-0.5B`) | **`10.4 tok/s`** / `3.6 tok/s` | **`7.74 tok/s`** (`SmolLM2-135M`) / **`2.83 tok/s`** (`Qwen2.5-0.5B`) | **Verified live on physical Honor ALT-LX3 (`0 NaN`, clean EOS)** |

### Exact 24-Layer Full-Model Perplexity on 2,257 Tokens (2,252 Evaluated Predictions) — Including Real Mainline `llama.cpp` External Baselines ([`qwen25_full_model_perplexity.csv`](benchmarks/results/qwen25_full_model_perplexity.csv), [`qwen25_llamacpp_external_ppl.csv`](benchmarks/results/qwen25_llamacpp_external_ppl.csv))

| Method | Quantization / LUT | Size / `bpw` | Mean NLL | Perplexity (PPL ↓) | Honest Scientific Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `FP32` Reference (`Q8_0`) | Lossless 24-layer ref | `32.0 bpw` | `3.0400` | **`20.91`** | Ground-truth baseline (`chunk = 512`, `0 NaN`) |
| `llama.cpp Q4_K_M` *(external)* | Mixed K-quant (`Q4_K`/`Q6_K`) | `379.4 MB` | `3.0769` | **`21.69`** | Mainline mixed-precision leader (larger file) |
| `llama.cpp Q3_K_M` *(external)* | Mixed K-quant (`Q3_K`/`Q4_K`/`Q5_K`) | `339.0 MB` | `3.1746` | **`23.92`** | Mixed-precision (`Q3_K_M` is larger than `Q4_0` on 0.5B) |
| **`dipolar-e8-llm` `E8 + FWHT-64` (`v1.2`)** | **Pure 24-layer $`E_8`$ + `FWHT-64` (`0 B LUT`)** | **`4.625 bpw`** (`272.6 MB` VRAM incl. E8 LM-head) | **`3.1840`** | **`24.14`** | **Beats real `llama.cpp Q4_0 --pure` (`-2.6%`, `335.8 MB`) & `IQ3_XXS` (`-5.0%`, `324.6 MB`) with `0 B LUT` and `0` calibration!** |
| `llama.cpp Q4_0 --pure` *(external)* | Pure 24-layer `Q4_0` (`0 B LUT`) | `335.8 MB` (`4.50 bpw`) | `3.2105` | `24.79` | Real mainline `llama.cpp` pure 4-bit baseline ([`run_llamacpp_baseline.ps1`](scripts/run_llamacpp_baseline.ps1)) |
| `llama.cpp IQ3_XXS` *(external)* | Mixed **LUT** I-quant (`iq3_xxs`/`iq4_nl`/`q5_0`) | `324.6 MB` | `3.2357` | `25.42` | Uses lookup-table grid + upgrades sensitive layers |
| `Q4_0-style` *(internal symmetric)* | Pure 24-layer block-32 symmetric | `4.500 bpw` | `3.2464` | `25.70` | Internal symmetric 4-bit baseline (`+6.4%` worse than `E8+FWHT-64`) |
| `E8 Raw` (`v1.0`, no `FWHT-64`) | Pure 24-layer $`E_8`$ (`0 B LUT`) | `4.625 bpw` | `3.2900` | `26.84` | `FWHT-64` cuts `E8` 4-bit PPL by `-10.1%` at `-3.6%` legacy speed (`20.49` vs `21.25 tok/s`) |
| `llama.cpp Q2_K` *(external)* | Mixed K-quant (`q2_K`/`q3_K`/`q4_K`) | `322.9 MB` | `3.3054` | `27.26` | Survives on 0.5B only by keeping key layers at 3–4 bit |
| **`dipolar-e8-llm` `E8 + FWHT-64` (`v1.2`)** | **Pure 24-layer $`E_8`$ + `FWHT-64` (`0 B LUT`)** | **`3.625 bpw`** (`230.0 MB` VRAM incl. E8 LM-head) | **`4.3185`** | **`75.08`** | **Cuts `Q3_0-style` PPL by `-41.3%` (`-16.5%` vs `v1.0`); fluent on short prompts, degraded on complex tasks** |
| `E8 Raw` (`v1.0`, no `FWHT-64`) | Pure 24-layer $`E_8`$ (`0 B LUT`) | `3.625 bpw` | `4.4989` | `89.92` | `v1.0.0` baseline (`-29.8%` vs `Q3_0-style`) |
| `Q3_0-style` *(internal symmetric)* | Pure 24-layer block-32 symmetric | `3.500 bpw` | `4.8521` | `128.01` | Internal symmetric 3-bit baseline |

> **2-Bit (`2.625 bpw`) — Honest Status in `v1.3.0`:** `FWHT-64` cuts raw `E8 2.625 bpw` PPL by **4.5×** (`6.74M` → `1.49M`, beating `Q2_0-style` `3.24M` by 2.2×), but pure data-free 2-bit on a tiny `0.5B` model still collapses end-to-end without Hessian/GPTQ/iMatrix calibration (notice `llama.cpp Q2_K` only survives by upgrading critical layers to 3–4 bit). We keep `2.625 bpw` marked experimental until Hessian/iMatrix calibration or larger-model (`7B+`) validation is added.

---

## Real Multi-GPU Benchmarks on Google `Gemma-4-26B-A4B-it` (`4.625 / 3.625 / 2.625 bpw`)

Measured via `vkCmdWriteTimestamp` on `DEVICE_LOCAL` VRAM ([`vulkan_dense_bpw_e8_gemma4.csv`](benchmarks/results/vulkan_dense_bpw_e8_gemma4.csv), `0 B LUT`, `0 NaN`):

![Dense E8 Superblocks on Real Gemma-4-26B-A4B](figures/animations/04_dense_bpw_gemma4_amd_igpu_vs_rtx.gif)

| GPU Device | Real `Gemma-4-26B` Layer | True `bpw` | FP32 | Dense $`E_8`$ | Speedup | Eff. / Phys. BW | RelErr $`E_8`$ vs Scalar | Softmax KL ($`E_8`$ vs Scalar) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **RTX 5060 Ti** | `blk.29.attn_output` (`2816×8192`) | **4.625** (`6.9×`) | `0.250 ms` | **`0.073 ms`** | **`3.40×`** | **`1,256` / `181.6 GB/s`** | `0.0924` vs `0.1024` (**`-9.8%`**) | `0.0292` vs `0.0394` (**`-25.9%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | **4.625** (`6.9×`) | `0.128 ms` | **`0.038 ms`** | **`3.35×`** | **`1,210` / `174.8 GB/s`** | `0.0891` vs `0.0990` (**`-10.0%`**) | `0.0100` vs `0.0150` (**`-33.3%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | **3.625** (`8.8×`) | `0.128 ms` | `0.127 ms` | `1.01×` | `363` / `41.2 GB/s` | `0.1787` vs `0.2115` (**`-15.5%`**) | `0.0429` vs `0.0999` (**`-57.1%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | **2.625** (`12.2×`) | `0.128 ms` | **`0.067 ms`** | **`1.91×`** | **`687` / `56.4 GB/s`** | `0.4139` vs `0.4787` (**`-13.6%`**) | `0.2034` vs `0.4327` (**`-53.0%`**) |
| **AMD iGPU** | `blk.29.ffn_gate` (`2112×2816`) | **4.625** (`6.9×`) | `0.899 ms` | **`0.264 ms`** | **`3.41×`** | **`90.0` / `13.0 GB/s`** | `0.0917` vs `0.0997` (**`-8.0%`**) | `0.0076` vs `0.0082` (**`-7.3%`**) |
| **AMD iGPU** | `blk.29.attn_q` (`4096×2816`) | **2.625** (`12.2×`) | `2.178 ms` | **`0.552 ms`** | **`3.95×`** | **`84.0` / `6.9 GB/s`** | `0.4143` vs `0.4787` (**`-13.5%`**) | `0.2012` vs `0.4327` (**`-53.5%`**) |
| **AMD iGPU** | `blk.29.attn_output` (`2816×8192`) | **2.625** (`12.2×`) | `4.526 ms` | **`1.135 ms`** | **`3.99×`** | **`81.0` / `6.7 GB/s`** | `0.4211` vs `0.4824` (**`-12.7%`**) | `0.7236` vs `0.9332` (**`-22.5%`**) |

### 30-Layer Deep Residual Cascade (`blk.0` → `blk.29` of `Gemma-4-26B-A4B`, `178.4M` Real Weights)

Full 30-layer Pre-LN cascade ([`gemma4_30layer_cascade.csv`](benchmarks/results/gemma4_30layer_cascade.csv)):
- **2-bit (`2.625 bpw` vs `Q2_0`):** **`-12.8%` mean RelErr**, **`-24.9%` mean Softmax KL**, **`-20.6%` cumulative 30-layer cascade KL** (`CosSim 0.7705` vs `0.7039`).
- **3-bit (`3.625 bpw` vs `Q3_0`):** **`-10.1%` mean KL**, **`-10.4%` cumulative 30-layer cascade KL** (`CosSim 0.9511` vs `0.9444`).
- **4-bit (`4.625 bpw` vs `Q4_0`):** **`-16.9%` mean Softmax KL** across all 30 layers.

### $`O(8)`$ Conway–Sloane $`E_8`$ Quantizer (`13.94×` vs 240-Root Brute-Force Scan, `0 B LUT`)

![E8 LLM Quantization](figures/animations/01_e8_llm_quantization_mse_and_speed.gif)

### Branchless Zero-`NaN` RMSNorm (`1.58 T/s`) & Bounded AdamW (`1.42 T/s`)

![Branchless RMSNorm & AdamW](figures/animations/02_branchless_rmsnorm_and_adam_stability.gif)

---

## Lean 4 Machine-Checked Verification (`35` Declarations = `34` Theorems + `1` Lemma, `0 sorry`)

- **[`NormalizationAndE8Invariants.lean`](lean_project/DipolarLLMKernels/NormalizationAndE8Invariants.lean) (8 theorems + 1 helper lemma `int_sq_sub_even`):** `dipolarRMSNorm` global bound $`\frac{1}{2\varepsilon}`$, `dipolarAdamWStep` bound, $`D_8`$/$`E_8`$ even-norm parity, minimum shell $`\ge 2`$, Type-I/II witnesses.
- **[`TransformerRoPEAndSoftmaxInvariants.lean`](lean_project/DipolarLLMKernels/TransformerRoPEAndSoftmaxInvariants.lean) (7 theorems):** Exact 2D RoPE isometry, trig-free Rational Cayley RoPE, FWHT-2/FWHT-4 energy scaling, Softmax shift invariance & simplex validity, `HasDerivAt` of dipolar RMSNorm.
- **[`E8PackingAndBitInvariants.lean`](lean_project/DipolarLLMKernels/E8PackingAndBitInvariants.lean) (15 theorems):** Covering radius inequality $`1 < 8\cdot(1/2)^2`$, zero-byte coset-sign bijection, **10 SAT/LRAT `bv_decide` GPU bit-packing proofs** (lossless `8×4`, `8×3`, `8×2`, dense `16×2`-bit word, 4-superblock coset byte, **3-bit cross-word straddling lanes `w10`/`w21`**, lane isolation, parity flip, Llama-3 indexing, KV-cache bounds), exact compression hierarchy `2.625 < 3.625 < 4.625 < 32`, strict perplexity monotonicity, and `< 1/12` FP32 VRAM scaling law.

> **Formal Scope Note:** Lean 4 verifies a mathematical and executable `BitVec 32` / $`\mathbb{R}`$ specification of the layout and kernel formulas, not formal compiler refinement of SPIR-V/GLSL/Metal machine code. Cross-language packing consistency is validated deterministically over 1,000 random vectors in [`scripts/verify_lean_shader_golden.py`](scripts/verify_lean_shader_golden.py), and FP32 `0 NaN` safety is verified via VRAM readback.

---

## Academic Papers & Dipolar Geometry Series

- **Papers (EN & ES):** [`DIPOLAR_GPU_LLM_KERNELS.pdf`](papers/DIPOLAR_GPU_LLM_KERNELS.pdf) · [`.md`](papers/DIPOLAR_GPU_LLM_KERNELS.md) · [`.tex`](papers/DIPOLAR_GPU_LLM_KERNELS.tex) | [`KERNELS_GPU_LLM_DIPOLARES_ES.pdf`](papers/KERNELS_GPU_LLM_DIPOLARES_ES.pdf) · [`.md`](papers/KERNELS_GPU_LLM_DIPOLARES_ES.md)
- **[dipolar-gpu-shaders](https://github.com/airoman/dipolar-gpu-shaders)** (`10.5281/zenodo.24964900`) — Zero-`NaN` branchless GPU compute shader suite (Vulkan / CUDA / WGSL)
- **[dipolar-octonion-geometry](https://github.com/airoman/dipolar-octonion-geometry)** (`10.5281/zenodo.24741411`) — Octonionic $`E_8`$ / Fano plane & 64D manifold geometry (Lean 4)
- **[dipolar-geometry](https://github.com/airoman/dipolar-geometry)** (`10.5281/zenodo.24741432`) · **[dipolar-singularity-resolution](https://github.com/airoman/dipolar-singularity-resolution)** (`10.5281/zenodo.24639841`)

Licensed under [Apache-2.0](LICENSE). See [`CITATION.cff`](CITATION.cff).
