# Threats to Validity & Honest Scope (`v1.3.0`)

To make independent evaluation straightforward, we explicitly document the methodological boundaries of `v1.3.0`:

1. **Single Small Model for Full-Model Perplexity (`Qwen2.5-0.5B-Instruct`, `2,252` Predictions):**
   - Full 24-layer perplexity is measured on `Qwen2.5-0.5B-Instruct` (`2,257` tokens / `2,252` evaluated predictions from `benchmarks/eval_corpus_2k.txt`). Larger models (`1.5B–32B`) on WikiText-2 (`≥10k` tokens) are not yet evaluated end-to-end; `Gemma-4-26B-A4B` is evaluated at layer-level and 30-layer residual cascade (`scripts/eval_gemma4_30layer_cascade.py`).
2. **External `llama.cpp` Comparison Nuances (`scripts/run_llamacpp_baseline.ps1`):**
   - `E8 + FWHT-64` (`4.625 bpw`, `272.6 MB` active VRAM incl. E8 LM-head, `0 B LUT`, zero calibration) beats real mainline `llama.cpp Q4_0 --pure` (`24.79` vs `24.14`, `335.8 MB` file) and `llama.cpp IQ3_XXS` (`25.42`, `324.6 MB` file).
   - However, `llama.cpp`'s mixed-precision `Q4_K_M` (`21.69`, `379.4 MB`) and `Q3_K_M` (`23.92`, `339.0 MB`) still lead on PPL because they upgrade sensitive tensors to higher bit-widths. All `llama.cpp` runs are reproducible via `scripts/run_llamacpp_baseline.ps1` without `imatrix`.
3. **3-Bit (`3.625 bpw`) Quality Degradation & 2-Bit (`2.625 bpw`) Collapse on `0.5B`:**
   - At `3.625 bpw`, `E8 + FWHT-64` cuts PPL by `-41.3%` vs `Q3_0-style` (`75.08` vs `128.01`), but `PPL = 75` still yields degraded/repetitive output on complex prompts on a tiny `0.5B` model (fluent on some short prompts, degraded on others).
   - At `2.625 bpw`, `FWHT-64` lowers raw `E8` PPL from `6.74M` to `1.49M`, which is **still collapsed** end-to-end on `0.5B` without Hessian/GPTQ/iMatrix calibration. `2.625 bpw` remains **experimental**.
4. **Throughput Variance Across Burst Lengths (`RTX 5060 Ti`):**
   - Our `1-Submit/Token` GPU-resident engine achieved `325.43 tok/s` on a `64`-token greedy decode on `RTX 5060 Ti`, while independent runs on `47`-token bursts measured `~214 tok/s` (`~6.7×–9.5×` over `v1.0.0`). Throughput varies with GPU clock boost state, prompt length, and decode length.
5. **Executable Specification vs. Compiler Refinement in Lean 4:**
   - Our 39 Lean 4 declarations (`38 theorems + 1 lemma`, compiled in CI via `lake build DipolarLLMKernels`) certify `BitVec 32` packing layouts (including `fp16_kv_pack_roundtrip` and IEEE-754 `packHalf2x16_finite_never_fp32_nan_or_inf`), `FWHT-8` orthogonality/involution/RHT inner-product invariance, online streaming softmax rescaling, temperature softmax shift invariance, and `RMSNorm`/`AdamW` real-analysis bounds — **not** formal compiler refinement of SPIR-V or Metal machine code. `scripts/verify_lean_shader_golden.py` performs source-pattern + golden-vector checks (not live GPU execution); numerical accuracy is verified by `--selftest` / `--gpu-selftest` (Vulkan) and `--selftest` / `--selftest-ops` (Metal).
6. **Platform Coverage Gaps:**
   - **Apple Silicon Metal:** `engine/dipolar_e8_chat_metal.mm` (1-Submit/Token GPU-resident Metal with `--selftest`) was verified live on one physical Apple Silicon device (**MacBook Air M1, 8 GB, fanless**: **`59.05 tok/s`** decode over `256` tokens in `4.34s`, **`70.9 tok/s`** prefill, `0 NaN`, and `~43.5 GB/s` physical GEMV BW = `64%` of M1 peak); M2/M3/M4 Pro/Max rows remain memory-bandwidth projections.
   - **Android:** The `≈1.4 MB` APK builds reproducibly in CI and ran live on one physical device (**Honor ALT-LX3 / Snapdragon 680 / Adreno 610**: `7.74 tok/s` on `SmolLM2-135M`, `2.83–3.6 tok/s` on `Qwen2.5-0.5B`, `0 NaN`); flagship Adreno 740/830 and Mali rows remain projections.
7. **Isolated `13.941×` Speedup Baseline:**
   - The `13.941×` isolated kernel speedup compares Conway–Sloane's $O(8)$ table-free decoder against a **240-root brute-force codebook scan**, not against QuIP# or QTIP's CUDA LUT kernels.
8. **OpenAI Server (`dipolar-llm serve`) Practical Limits (`v1.3.0`):**
   - **Context window (`--ctx`):** When a multi-turn session approaches `--ctx`, the server proactively resets KV-cache (`kv_reused: false, ctx_reset: true`) and re-prefills the prompt cleanly; set `--ctx` ≥ your expected session length (default `4096`, up to `16384` with FP16 KV-cache).
   - **Tool calling (`tool_calls`):** The OpenAI tool schema + `<tool_call>` / bare-JSON parser is implemented and regression-tested in CI (`scripts/test_openai_server_regression.py`), but there is no grammar/JSON-schema constrained sampler yet; reliable multi-step tool calling requires `≥1.5B` models (e.g., `Qwen2.5-Coder-3B/7B`) rather than `0.5B`.
