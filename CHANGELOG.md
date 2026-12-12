# Changelog

## [1.3.0] — 2026-12-12
### Added
- **Zero-Dependency OpenAI-Compatible Local HTTP Server (`dipolar-llm serve`, `engine/dipolar_openai_server.py`):**
  - Exposes `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (streaming SSE + non-streaming JSON + CORS) on Windows, Linux, macOS Apple Metal, and Termux Android — connect **OpenCode, Continue, Cline, Roo Code, Aider, Open WebUI, or VS Code (BYOM)** directly to `http://127.0.0.1:8080/v1`.
  - **Automatic GPU KV-Cache Prefix Reuse (`kv_reused: true`):** Multi-turn requests only prefill the new user turn delta (zero re-prefill of conversation history).
  - **Qwen2.5 / Qwen3 Tool Calling (`<tool_call>...</tool_call>` → OpenAI `tool_calls` JSON):** Enables local coding agents to invoke tools directly.
- **FP16-Packed GPU KV-Cache (`packHalf2x16` in Vulkan 1.1+ / native `half2` in Apple Metal) + FP16 Host Embeddings:**
  - Cuts KV-cache VRAM in **half** (`--ctx 4096` default, up to `16384` tokens on 8–16 GB devices) and cuts host embedding RAM in **half** (`519.3 MiB` → `259.6 MiB` on `Qwen2.5-0.5B`, lowering MacBook Air M1 total RSS from `~803 MiB` → `~555 MiB`).
- **GPU Top-256 Stratified Sampling (`--temp`, `--top-p`, `--repeat-penalty`):**
  - Keeps 1 single `vkQueueSubmit` / `MTLCommandBuffer` per token (returns 2 KB candidate table only when sampling is enabled; 0 overhead on greedy `temp=0`).
  - Verified live bit-identically across **NVIDIA RTX 5060 Ti (`393.43 tok/s` greedy / `358.25 tok/s` Top-256 KV-reuse, `0 NaN`)** and **2-CU AMD Radeon iGPU (`83.88 tok/s` / `80.78 tok/s` Top-256 KV-reuse, `0 NaN`)**.
- **4 New Machine-Checked Lean 4 Theorems (`39` Declarations Total: `38` Theorems + `1` Lemma, `0 sorry`, compiled with `lake build DipolarLLMKernels`):**
  - `fp16_kv_pack_roundtrip` (`BitVec 32` SAT/LRAT `bv_decide`): bit-exact 2×16-bit KV-cache pack/unpack across all `2^32` states.
  - `packHalf2x16_finite_never_fp32_nan_or_inf` (`BitVec 32` SAT/LRAT `bv_decide`): IEEE-754 hardware-safety proof that finite clamped `half2` KV pairs can never form an FP32 NaN/Inf bit pattern in `float[]` buffers.
  - `online_softmax_rescaling_invariant` (Real Analysis): exact FlashAttention / online streaming GQA softmax rescaling proof.
  - `temperature_softmax_shift_invariant` (Real Analysis): exact shift invariance and strict positivity of temperature-scaled Top-256 sampling (`T > 0`).

## [1.2.0] — 2026-12-11
### Added
- **100% GPU-Resident Single-CommandBuffer Vulkan 1.1+ Engine (`engine/dipolar_e8_gpu_resident.hpp`, `shaders/dipolar_e8_transformer_ops.comp`, `engine/dipolar_e8_resident_cli.cpp`):**
  - Eliminates all 168 per-layer CPU↔GPU syncs per token — runs all 24 Transformer layers, Dipolar RMSNorm (`0 NaN`), `FWHT-64`, NeoX & Llama interleaved RoPE, GPU KV-cache, Online Streaming GQA Attention, overflow-proof `SiLU`, Residual Add, Dense $E_8$ GPU LM-head, and GPU Argmax in **1 single `vkQueueSubmit`** (8 bytes read back per token). Includes `--selftest` and explicit rejection of unsupported `--fwht` values.
  - **6.7×–9.5× Desktop Speedup (`Qwen2.5-0.5B-Instruct`, `4.625 bpw E8 + FWHT-64`, `0 B LUT`, `0 NaN`):** **NVIDIA RTX 5060 Ti** reaches **`214–325.43 tok/s`** (`214.05` on 47-tok bursts; `325.43` on 64-tok greedy, `272.6 MB` VRAM incl. LM-head); **2-CU AMD Radeon iGPU** reaches **`23.99 tok/s`** decode / **`29.5 tok/s`** prefill (`0 NaN`).
- **16-Row Coalesced + `shared s_x[1024]` Mobile/iGPU GEMV Shader (`shaders/dipolar_e8_dense_gemv.comp`):** Raises lane occupancy from `43.7%` → `87.5%` on `D = 896` (`2.6×–3.4×` speedup on budget mobile GPUs).
- **Native Zero-Bloat Android Chat APK (`android/`, `≈1.4 MB`, `arm64-v8a`, Vulkan 1.1+, zero root):** Built in CI (`./gradlew assembleDebug`); verified live on a physical **Qualcomm Snapdragon 680 / Adreno 610** (`Honor ALT-LX3`): `SmolLM2-135M` **`7.74 tok/s`** (`74.3 MB` VRAM, `0 NaN`) and `Qwen2.5-0.5B` **`2.83–3.6 tok/s`** (`272.6 MB` VRAM, `0 NaN`). Termux script (`scripts/build_android_termux.sh`) also builds the fast GPU-resident engine.
- **100% GPU-Resident 1-CommandBuffer/Token Native Apple Silicon Metal Engine (`engine/dipolar_e8_chat_metal.mm`, `shaders/dipolar_e8_dense_gemv.metal`):** Packs all 24 layers (`197.3 MiB`) + tied LM-head (`75.1 MiB` E8 vs `519.3 MiB` FP32; `272.61 MiB` packed E8 GPU weights + `519.3 MiB` FP32 `tok_embd` host lookup ≈ `803 MiB` total RSS) and executes RMSNorm, `FWHT-64`, RoPE, KV-cache, Online GQA Attention, SwiGLU, LM-head, and Argmax in **1 single `MTLCommandBuffer`/token** (`0 B LUT`, zero Vulkan/MoltenVK). Includes `--selftest` (GEMV) + `--selftest-ops` (RMSNorm/RoPE/GQA/SiLU/Argmax vs CPU FP32) and `xcrun metal` shader compilation in CI. Verified live on a fanless **Apple MacBook Air M1 (8 GB)**: **`59.05 tok/s`** decode (`256 tok` in `4.34s`, **`10.7×`** vs legacy `5.5 tok/s`) / **`70.9 tok/s`** prefill, **`0 NaN`**.
- **Persistent Multi-Turn GPU KV-Cache Conversation Context (`--interactive` / `-i`, `--ctx 2048`) Across All Platforms:** Windows/Linux/Termux (`dipolar-llm chat -i`), Apple Silicon Metal (`dipolar-llm chat -i`), and Android APK (persistent KV-cache across messages + `New Chat` reset button) now retain full multi-turn conversation memory directly in the GPU KV-cache with zero re-prefill of previous turns (`/reset` to clear, automatic rollover at context limit).
- **Native Apple Metal `--selftest`, Reproducible `scripts/run_llamacpp_baseline.ps1`, Full Multi-Platform CI (`resident`, `Lean 4 lake build`, `macOS Metal compile+selftest+bench`, `Android APK`), and Replaced Trivial Theorem 34 with `fwht8_rht_involution` (`35` Declarations, `0 sorry`).**

## [1.1.0] — 2026-12-11
### Added
- **Block-64 Fast Walsh-Hadamard Incoherence Pre-Rotation (`FWHT-64`, `0 B LUT`, exact `1/8 = 2^-3` scaling):** Fused offline into the 64-weight $E_8$ superblock packer (`pack_dense_e8`) and online into the L1-cached activation vector before Vulkan GEMV dispatch — zero extra VRAM, zero LUTs, zero extra FLOPs inside the GPU weight-streaming inner loop (`--fwht 64|8|0` CLI flag, default `64`).
- **4-Bit & 3-Bit Full-Model Perplexity Breakthrough (`Qwen2.5-0.5B-Instruct`, `2,257` tokens / `2,252` evaluated predictions):**
  - **`E8 + FWHT-64` (`4.625 bpw`, `0 B LUT`)** drops from `26.84` → **`24.14`** (`-10.1%` vs `v1.0.0`), flipping 4-bit from a loss into a win over `Q4_0-style` (`25.70`, `-6.0%`), **real mainline `llama.cpp Q4_0 --pure` (`24.79`, `-2.6%`)**, and **real mainline `llama.cpp IQ3_XXS` (`25.42`, `-5.0%`)**.
  - **`E8 + FWHT-64` (`3.625 bpw`, `0 B LUT`)** drops from `89.92` → **`75.08`** (`-16.5%` vs `v1.0.0`, **`-41.3%`** vs `Q3_0-style` `128.01`).
  - **`E8 + FWHT-64` (`2.625 bpw`)** drops `4.5×` (`6.74M` → `1.49M`), still requiring Hessian/GPTQ/iMatrix calibration for 0.5B end-to-end chat (transparently documented).
- **Direct External Mainline `llama.cpp` Perplexity Benchmark (`benchmarks/results/qwen25_llamacpp_external_ppl.csv`):** Apples-to-apples evaluation of real `llama-quantize` GGUFs (`Q4_K_M`, `Q4_0 --pure`, `Q3_K_M`, `IQ3_XXS`, `Q2_K`) on the exact same `2,252` predictions.
- **Native Apple Silicon Metal End-to-End Chat (`engine/dipolar_e8_chat_metal.mm`) & Coalesced Metal Kernel (`shaders/dipolar_e8_dense_gemv.metal`):** Full zero-copy `MTLResourceStorageModeShared` live chat on macOS (`dipolar-llm chat` auto-selects Metal on Darwin) with batched `Q/K/V` and `Gate/Up` command buffers; unit-stride coalesced `sb = simd_lane` SoA loads + `float4` activation loads + folded `bias_h`; and batched single-`MTLCommandBuffer` hardware GPU timestamp benchmarking (`4096²` + `16384²`) reporting Physical GB/s first.
- **4 New Machine-Checked Lean 4 Theorems (`35` Declarations Total: `34` Theorems + `1` Lemma, `0 sorry`):** `fwht8_energy_scaling`, `fwht8_involution`, `fwht8_rht_inner_product_preserving` (exact GEMV dot-product invariance for arbitrary Rademacher sign masks), and `fwht64_single_spike_incoherence`.

## [1.0.0] — 2026-12-11
### Added
- **Dense $E_8$ 64-weight SoA Superblocks (`4.625 / 3.625 bpw` production, `0 B LUT`, `0 NaN`):** Vulkan 1.4 (`shaders/dipolar_e8_dense_bpw.comp`, `shaders/dipolar_e8_dense_gemv.comp`), native Apple Silicon Metal (`shaders/dipolar_e8_dense_gemv.metal`), CUDA (`.cuh`), and WebGPU (`.wgsl`).
- **End-to-End Vulkan 1.4 Chat & Perplexity Engine (`engine/dipolar_e8_chat_vulkan.cpp`):** Live autoregressive chat (`21.25 tok/s` on 2-CU AMD Radeon iGPU, `34.19 tok/s` on RTX 5060 Ti, identical greedy token IDs on the 47-token prompt), `--selftest` binary check, and `--ppl` full-model evaluator.
- **2,257-Token (`2,252` Evaluated Predictions) Full-Model Perplexity Benchmark (`benchmarks/eval_corpus_2k.txt`):** `E8 3.625 bpw` achieves `PPL = 89.92` vs `128.01` for `Q3_0-style` (`-29.8%`, `FP32 = 20.91`, `0 NaN`).
- **30-Layer Real `Gemma-4-26B-A4B` Residual Cascade (`scripts/eval_gemma4_30layer_cascade.py`)** and multi-GPU Vulkan 1.4 `Gemma-4-26B` GEMV benchmarks (`1,256 GB/s` eff RTX 5060 Ti, `90.0 GB/s` eff AMD iGPU).
- **31 Machine-Checked Lean 4 Declarations (`30 theorems + 1 lemma`, `0 sorry`, `10` SAT/LRAT `bv_decide` proofs)** + cross-language contract verifier (`scripts/verify_lean_shader_golden.py`).
- **Unified CLI (`dipolar-llm doctor | chat | ppl | bench-ollama | cascade | verify --no-lean`)**, interactive Device Compatibility Calculator (`demo/can_my_device_run_this_llm.html`), `REPRODUCE.md`, `docs/THREATS_TO_VALIDITY.md`, `benchmarks/results/index.json`, canonical Apache-2.0 `LICENSE` + `NOTICE`, and CI with `spirv-val` + `--selftest`.
