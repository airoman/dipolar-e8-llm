## `dipolar-e8-llm` v1.0.0 — LUT-Free Dense E8 LLM Engine (Vulkan 1.4 · Apple Metal · CUDA · WebGPU)

**Open, hardware-portable `3.625 / 4.625 bpw` E8 lattice LLM quantization and end-to-end Vulkan 1.4 / Apple Metal inference with `0 bytes` of lookup tables (`0 B LUT`), `0 NaN`, and `31` machine-checked Lean 4 declarations (`30 theorems + 1 lemma`, `0 sorry`).**

**Archived at Zenodo:** [10.5281/zenodo.25101767](https://doi.org/10.5281/zenodo.25101767)

### Highlights
- **3-Bit Full-Model Perplexity Win (`-29.8%` vs `Q3_0-style`):** On `2,257` encyclopedic tokens (`2,252` evaluated predictions, `Qwen2.5-0.5B-Instruct`, all 24 layers quantized), Dense $E_8$ `3.625 bpw` achieves **`PPL = 89.92`** vs **`128.01`** for block-32 symmetric `Q3_0-style` (`FP32 = 20.91`, `0 NaN`). *(Transparently: without `FWHT-8`, `E8 4.625 bpw` scores `26.84` vs `25.70` for `Q4_0-style`, and raw `2.625 bpw` is out of scope in `v1.0.0` pending fused `FWHT-8` in `v1.1.0`.)*
- **Live End-to-End Vulkan 1.4 Chat on Integrated AMD iGPU:** Streams `Qwen2.5-0.5B-Instruct` at **`21.25 tok/s`** (`4.625 bpw`, `197.29 MB` VRAM, `37`-token prompt, `47`-token greedy decode, `0 NaN`; `~17 tok/s` on short 8-token bursts) and **`16.32 tok/s`** at `3.625 bpw` (`154.63 MB` VRAM) — producing identical greedy token IDs to RTX 5060 Ti (`34.19 tok/s`).
- **Real Multi-GPU `Gemma-4-26B-A4B` Benchmarks:** **`1,256 GB/s` effective** (`181.6 GB/s` phys) on RTX 5060 Ti and **`90.0 GB/s` effective** on 2-CU AMD iGPU; `-24.9%` mean KL and `-20.6%` cumulative cascade KL across 30 real `blk.0–29` layers.
- **Native Apple Silicon Metal Backend:** `shaders/dipolar_e8_dense_gemv.metal` + `engine/bench_metal_macmini.mm` (`simd_sum`, zero MoltenVK).
- **Full Provenance & Verification:** `31` Lean 4 declarations (`0 sorry`, `10` `bv_decide` SAT/LRAT), cross-language contract verifier (`verify_lean_shader_golden.py`), binary `--selftest`, `spirv-val` CI, `benchmarks/results/index.json`, `REPRODUCE.md`, `docs/THREATS_TO_VALIDITY.md`, and canonical Apache-2.0 `LICENSE` + `NOTICE`.
