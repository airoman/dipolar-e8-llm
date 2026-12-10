# Changelog

## [1.0.0] — 2026-12-11
### Added
- **Dense $E_8$ 64-weight SoA Superblocks (`4.625 / 3.625 bpw` production, `0 B LUT`, `0 NaN`):** Vulkan 1.4 (`shaders/dipolar_e8_dense_bpw.comp`, `shaders/dipolar_e8_dense_gemv.comp`), native Apple Silicon Metal (`shaders/dipolar_e8_dense_gemv.metal`), CUDA (`.cuh`), and WebGPU (`.wgsl`).
- **End-to-End Vulkan 1.4 Chat & Perplexity Engine (`engine/dipolar_e8_chat_vulkan.cpp`):** Live autoregressive chat (`21.25 tok/s` on 2-CU AMD Radeon iGPU, `34.19 tok/s` on RTX 5060 Ti, identical greedy token IDs on the 47-token prompt), `--selftest` binary check, and `--ppl` full-model evaluator.
- **2,257-Token (`2,252` Evaluated Predictions) Full-Model Perplexity Benchmark (`benchmarks/eval_corpus_2k.txt`):** `E8 3.625 bpw` achieves `PPL = 89.92` vs `128.01` for `Q3_0-style` (`-29.8%`, `FP32 = 20.91`, `0 NaN`).
- **30-Layer Real `Gemma-4-26B-A4B` Residual Cascade (`scripts/eval_gemma4_30layer_cascade.py`)** and multi-GPU Vulkan 1.4 `Gemma-4-26B` GEMV benchmarks (`1,256 GB/s` eff RTX 5060 Ti, `90.0 GB/s` eff AMD iGPU).
- **31 Machine-Checked Lean 4 Declarations (`30 theorems + 1 lemma`, `0 sorry`, `10` SAT/LRAT `bv_decide` proofs)** + cross-language contract verifier (`scripts/verify_lean_shader_golden.py`).
- **Unified CLI (`dipolar-llm doctor | chat | ppl | bench-ollama | cascade | verify --no-lean`)**, interactive Device Compatibility Calculator (`demo/can_my_device_run_this_llm.html`), `REPRODUCE.md`, `docs/THREATS_TO_VALIDITY.md`, `benchmarks/results/index.json`, canonical Apache-2.0 `LICENSE` + `NOTICE`, and CI with `spirv-val` + `--selftest`.
