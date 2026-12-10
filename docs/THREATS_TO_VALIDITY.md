# Threats to Validity & Honest Scope (`v1.0.0`)

To make independent evaluation straightforward, we explicitly document the methodological boundaries of `v1.0.0`:

1. **Single Small Model for Full-Model Perplexity (`Qwen2.5-0.5B-Instruct`):**
   - Full 24-layer perplexity is currently measured on `Qwen2.5-0.5B-Instruct` (`2,257` tokens / `2,252` evaluated predictions from `benchmarks/eval_corpus_2k.txt`). Larger models (`7B–32B`) are evaluated at layer-level and 30-layer residual cascade (`Gemma-4-26B-A4B`), not yet end-to-end WikiText-2.
2. **Internal Block-32 Symmetric Baselines (`Q4_0-style / Q3_0-style / Q2_0-style`):**
   - Our `Q4_0-style`, `Q3_0-style`, and `Q2_0-style` baselines use an internal block-32 symmetric FP16-scale quantizer (`[-qmax, qmax]`) inside the identical C++ Transformer pipeline. They are **not** `llama.cpp`'s asymmetric `Q4_0` (`[-8, 7]`) or `Q4_K_M` super-quantizers. Direct comparison against external `llama.cpp` binaries is planned for `v1.1.0`.
3. **No Hadamard Pre-Rotation (`FWHT-8`) Yet in the End-to-End Packer:**
   - Without `FWHT-8` incoherence pre-rotation, `E8 4.625 bpw` trails `Q4_0-style` slightly on raw 4-bit PPL (`26.84` vs `25.70`, `+4.5%`), and raw `2.625 bpw` collapses on tiny `0.5B` layers (as does `Q2_0-style`). Therefore `2.625 bpw` is explicitly **out of scope for `v1.0.0` chat** until `FWHT-8` is fused in `v1.1.0`.
4. **Executable Specification vs. Compiler Refinement in Lean 4:**
   - Our 31 Lean 4 declarations (`30 theorems + 1 lemma`) certify a `BitVec 32` / `ℝ` mathematical specification of the packing layouts and kernel bounds, **not** formal compiler refinement of SPIR-V, GLSL, or Apple Metal machine code. Cross-language consistency is checked via `scripts/verify_lean_shader_golden.py` and `engine/dipolar_e8_chat_vulkan.cpp --selftest`, while FP32 `0 NaN` safety is verified empirically via VRAM readback.
5. **Measured vs. Projected Hardware Entries:**
   - Only **NVIDIA RTX 5060 Ti** and **AMD Radeon(TM) Graphics (2-CU iGPU)** are hardware-measured in `v1.0.0`. All Apple Silicon (M1–M4), AMD 780M/890M/Strix Halo, Steam Deck, and Intel Arc rows in the README are memory-bandwidth projections clearly labeled `[Projected]`.
6. **Isolated `13.941×` Speedup Baseline:**
   - The `13.941×` isolated kernel speedup compares Conway–Sloane's $O(8)$ table-free decoder against a **240-root brute-force codebook scan**, not against QuIP# or QTIP's CUDA LUT kernels.
