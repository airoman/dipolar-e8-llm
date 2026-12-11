# Dipolar E8 LLM (`v1.0.0`) — LUT-Free Dense 3.625 / 4.625-Bit $`E_8`$ LLM Engine (Vulkan · Apple Metal · CUDA · WebGPU)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25101767.svg)](https://doi.org/10.5281/zenodo.25101767)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Lean 4](https://img.shields.io/badge/Lean_4-v4.36.0_·_31_Declarations_(30_Theorems_%2B_1_Lemma)_·_0_sorry-16a34a.svg)](lean_project/DipolarLLMKernels/)
[![Vulkan 1.4 + Metal](https://img.shields.io/badge/Backends-Vulkan_1.4_%7C_Apple_Metal_%7C_CUDA_%7C_WGSL-dc2626.svg)](shaders/)
[![Live AMD iGPU Chat](https://img.shields.io/badge/Live_AMD_iGPU_Chat-21.25_tok%2Fs_(4.625_bpw%2C_47--tok_greedy)_·_0_NaN-7c3aed.svg)](engine/dipolar_e8_chat_vulkan.cpp)

**End-to-end LUT-free Dense $`E_8`$ lattice LLM inference (`3.625 / 4.625 bpw` production, `0 B LUT`, `0 NaN`) running LIVE on integrated AMD Radeon iGPUs (`21.25 tok/s` sustained 47-token greedy decode on a 2-CU desktop iGPU; `~17 tok/s` on 8-token bursts; `90 GB/s` eff on `Gemma-4-26B`), NVIDIA RTX (`1,256 GB/s` eff, `34.19 tok/s` chat), and native Apple Silicon Metal (Mac Mini M1–M4, `simd_sum` zero-LDS). Cuts full-model perplexity on `2,257` encyclopedic tokens (`2,252` evaluated predictions) by `-29.8%` at `3.625 bpw` vs block-32 symmetric `Q3_0-style` (`89.92` vs `128.01`), backed by 31 machine-checked Lean 4 declarations (`30 theorems + 1 lemma`, `0 sorry`) and cross-language packing verification.**

> **What Is New — and What Is Not:**
> - **Classical foundations (not claimed as new math):** The $`O(8)`$ table-free decoder is Conway–Sloane (1982); the branchless `RMSNorm`/`AdamW` stabilizer is smooth Tikhonov regularization.
> - **What this repository contributes:** (1) portable `0 B LUT` 64-weight SoA superblock GPU engineering across Vulkan 1.4 / Apple Metal / CUDA / WGSL, (2) machine-checked `BitVec 32` / $`\mathbb{R}`$ layout contracts in Lean 4 + cross-language verification (`scripts/verify_lean_shader_golden.py`, C++ `--selftest`), and (3) a transparent empirical map of **where $`E_8`$ wins (`3.625 bpw`: `-29.8%` PPL vs `Q3_0-style`) and where it does not (`4.625 bpw` trails `Q4_0-style` by `+4.5%` without `FWHT-8`; `2.625 bpw` is out of scope in `v1.0.0`)**.
> - **Provenance & Self-Audit:** [`benchmarks/results/index.json`](benchmarks/results/index.json) · [`REPRODUCE.md`](REPRODUCE.md) · [`docs/THREATS_TO_VALIDITY.md`](docs/THREATS_TO_VALIDITY.md) · **[Device Compatibility Calculator](demo/can_my_device_run_this_llm.html)**.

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

#### Option C: macOS Apple Silicon (Mac Mini / MacBook Air M1 · M2 · M3 · M4 — Zero Vulkan Required)
*Prerequisites: Xcode Command Line Tools (`xcode-select --install`) and Python 3.9+.*
```bash
git clone https://github.com/airoman/dipolar-e8-llm.git
cd dipolar-e8-llm
pip install -e .

# Compile & run native Apple Silicon Metal (0 B LUT, hardware simd_sum):
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
    engine/bench_metal_macmini.mm -o bench_metal_macmini
./bench_metal_macmini shaders/dipolar_e8_dense_gemv.metal
```

#### Option D: No GPU / Zero-Install Check (Any PC or Mac)
```bash
python python/dipolar_llm_kernels.py   # 5-second pure-Python E8 MSE (-14.65%) & zero-NaN check
```
Or open [`demo/can_my_device_run_this_llm.html`](demo/can_my_device_run_this_llm.html) / [`demo/e8_llm_quantizer_and_rmsnorm_lab.html`](demo/e8_llm_quantizer_and_rmsnorm_lab.html) directly in any browser.

---

### Step 2 — Commands Once Installed

*(You can run `dipolar-llm <cmd>` after `pip install -e .`, or `python dipolar_llm.py <cmd>` without installing.)*

```bash
# [Windows / Linux — Vulkan 1.4] Live end-to-end Dense E8 chat on your GPU:
dipolar-llm chat --gpu 0 --bits 4 --prompt "Explain how Vulkan compute runs local LLMs."   # Discrete GPU (RTX / RX)
dipolar-llm chat --gpu 1 --bits 4 --prompt "Explain how Vulkan compute runs local LLMs."   # Integrated AMD/Intel iGPU
dipolar-llm chat --gpu 1 --bits 3                                                          # 3.625 bpw (154.6 MB VRAM)

# [Windows / Linux — Vulkan 1.4] Multi-GPU GEMV benchmark on YOUR local Ollama GGUF model:
dipolar-llm bench-ollama

# [Windows / Linux / macOS] Exact 24-layer full-model Perplexity (FP32 vs E8 vs Q4_0/Q3_0/Q2_0):
dipolar-llm ppl

# [Windows / Linux / macOS — NumPy] 30-layer residual cascade & Softmax KL eval on local Ollama GGUF:
dipolar-llm cascade

# [Windows / Linux / macOS — Lean 4] Verify all 31 Lean 4 declarations (30 theorems + 1 lemma, 0 sorry) & golden packing:
dipolar-llm verify
```

---

## Supported Hardware & Devices (No NVIDIA GPU Required)

Unlike CUDA-only quantizers (`QuIP#`, `QTIP`, `Marlin`, `AWQ`, `ExLlamaV2`), Dipolar Dense $`E_8`$ runs natively across **Vulkan 1.4**, **Apple Metal**, **CUDA**, and **WebGPU** with `0 B LUT`.

| Platform / Chip Family | Example Devices | Backend | Unified / VRAM BW | What Fits & Speed (`3.625` / `4.625 bpw`) | Evidence |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **AMD Ryzen Desktop iGPU (2-CU)** | Ryzen 7000 / 9000 Series Integrated Radeon | **Vulkan 1.4** | `~14 GB/s` FP32 (`90 GB/s` eff) | **`[Measured]`** `Qwen2.5-0.5B` LIVE @ **`21.25 tok/s`** (`197 MB` VRAM, `0 NaN`); `Gemma-4-26B` layers @ **`3.4×–4.0×`** | **`[Measured]`** |
| **NVIDIA GeForce RTX (30 / 40 / 50)** | **RTX 5060 Ti** (measured), RTX 3060–5090 | **Vulkan 1.4 / CUDA** | `288–1,792 GB/s` | **`[Measured]`** `1,256 GB/s` eff on `Gemma-4-26B`; **`34.19 tok/s`** live chat on **RTX 5060 Ti** (`0 NaN`) | **`[Measured]`** |
| **Apple Silicon M1 / M2 (8 GB)** | MacBook Air M1 8 GB, Mac Mini M1/M2 8 GB | **Apple Metal** (`.metal`) | `68–100 GB/s` | `[Projected]` `Llama-3.1-8B` (`3.6 GB` @ 3.625) @ `~13–15 tok/s` (zero SSD swap) | `[Projected]` |
| **Apple Silicon M3 / M4 (16–24 GB)** | Mac Mini M4 16 GB, MacBook Air/Pro M3/M4 | **Apple Metal** (`.metal`) | `100–120 GB/s` | `[Projected]` `Qwen-2.5-14B` (`6.3 GB` @ 3.625) @ `~15–17 tok/s`; `Gemma-4-26B-A4B` @ `~45 tok/s` | `[Projected]` |
| **Apple Silicon M1–M4 Pro / Max / Ultra** | Mac Mini M4 Pro (48–64 GB), Mac Studio | **Apple Metal** (`.metal`) | `200–800 GB/s` | `[Projected]` `Qwen-2.5-32B` (`14.5 GB` @ 3.625) @ `~15–35 tok/s`; `Llama-3-70B` (`31.7 GB`) @ `~7–18 tok/s` | `[Projected]` |
| **AMD Ryzen Mobile & Handheld APUs** | **Radeon 680M / 780M / 890M**, Ryzen AI 9 HX 370, **ROG Ally**, **Legion Go**, **Steam Deck** | **Vulkan 1.4** | `64–120 GB/s` | `[Projected]` `Llama-3-8B` (`3.6 GB` @ 3.625) @ `~17–22 tok/s`; `Gemma-4-26B-A4B` @ `~34 tok/s` | `[Projected]` |
| **AMD Ryzen AI Max (Strix Halo)** | 32–128 GB Unified-Memory Mini-PCs & Laptops | **Vulkan 1.4** | `256 GB/s` | `[Projected]` `Qwen-2.5-32B` @ `~14 tok/s`; `Gemma-4-26B-A4B` @ `~95 tok/s` | `[Projected]` |
| **AMD Discrete GPUs & Intel Arc** | Radeon RX 6600–9070, Core Ultra (Meteor/Lunar Lake), Arc A770 / B580 | **Vulkan 1.4** | `80–960 GB/s` | `[Projected]` Zero-CUDA native Vulkan 1.4 compute (Windows & Linux) | `[Projected]` |
| **Any Browser (Zero Install)** | Chrome / Edge / Safari (Desktop & Mobile) | **WebGPU (`.wgsl`)** | Device-dependent | Browser-side $`E_8`$ dequantization + interactive HTML labs | WGSL included |

*\*Speeds marked **Measured Live** are directly timed on our RTX 5060 Ti and 2-CU AMD Radeon iGPU; other rows are memory-bandwidth projections (`tok/s ≈ effective_BW / active_model_bytes`). `4.625 bpw` and `3.625 bpw` run out-of-the-box in `v1.0.0`; `2.625 bpw` pairs with fused `FWHT-8` pre-rotation in `v1.1.0` for small/dense models.*

---

## Live End-to-End Chat & Exact Full-Model Perplexity (`Qwen2.5-0.5B-Instruct`, All 24 Layers)

### Live Autoregressive Chat (`engine/dipolar_e8_chat_vulkan.cpp`, `0 B LUT`, `0 NaN`)

| Device | Mode | Active Weight VRAM | Prefill | Live Decode Speed | Output Fidelity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AMD Radeon iGPU** (2-CU integrated, no NVIDIA) | **Dense $`E_8`$ `4.625 bpw`** | **`197.29 MB`** | `21.2 tok/s` | **`21.25 tok/s`** *(47-tok greedy; `~17 tok/s` on 8-tok bursts)* | **Identical greedy token IDs** on the 47-token prompt (`0 NaN`) |
| **AMD Radeon iGPU** (2-CU integrated, no NVIDIA) | **Dense $`E_8`$ `3.625 bpw`** | **`154.63 MB`** | `16.1 tok/s` | **`16.32 tok/s`** | Coherent structured English (`0 NaN`) |
| **NVIDIA RTX 5060 Ti** | **Dense $`E_8`$ `4.625 bpw`** | **`197.29 MB`** | `35.0 tok/s` | **`34.19 tok/s`** | **Identical greedy token IDs** to AMD iGPU (`0 NaN`) |

### Exact 24-Layer Full-Model Perplexity on 2,257 Tokens (2,252 Evaluated Predictions) ([`qwen25_full_model_perplexity.csv`](benchmarks/results/qwen25_full_model_perplexity.csv), [`eval_corpus_2k.txt`](benchmarks/eval_corpus_2k.txt))

| Method | True `bpw` | Mean NLL | Perplexity (PPL ↓) | Non-Finite | Honest Scientific Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `FP32` Reference (`Q8_0`) | `32.000` | `3.0400` | `20.91` | `0` | Lossless 24-layer baseline (`chunk = 512`) |
| **Dense $`E_8`$ `4.625 bpw`** vs `Q4_0-style` *(block-32 symmetric)* | `4.625` vs `4.500` | `3.2900` vs `3.2464` | `26.84` vs `25.70` (`+4.5%`) | `0` | Fluent chat (`21.25 tok/s` AMD iGPU); without `FWHT-8`, `Q4_0-style` edges out `E8` on raw 4-bit PPL |
| **Dense $`E_8`$ `3.625 bpw`** vs `Q3_0-style` *(block-32 symmetric)* | `3.625` vs `3.500` | **`4.4989`** vs `4.8521` | **`89.92`** vs `128.01` (**`-29.8%`**) | `0` | **Dense $`E_8`$ beats `Q3_0-style` by `-38.1` PPL (`-29.8%`)** across 2,252 predictions with `0 B LUT` |

> **2-Bit (`2.625 bpw`) — Out of Scope in `v1.0.0` (Requires `FWHT-8` in `v1.1.0`):** On `Qwen2.5-0.5B-Instruct` without Hadamard (`FWHT-8`) pre-rotation, both raw `E8 2.625 bpw` (`PPL = 6.74M`) and `Q2_0-style` (`PPL = 3.24M`) collapse end-to-end (recorded transparently in `qwen25_full_model_perplexity.csv`), even though `E8 2.625 bpw` cuts 30-layer cascade KL by `-24.9%` on `Gemma-4-26B`. We keep `2.625 bpw` out of the `v1.0.0` production headline until `FWHT-8` is fused in `v1.1.0`.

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

## Lean 4 Machine-Checked Verification (`31` Declarations = `30` Theorems + `1` Lemma, `0 sorry`)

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
