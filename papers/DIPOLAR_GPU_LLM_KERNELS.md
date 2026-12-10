# LUT-Free Dense $E_8$ Lattice Quantization (2.625–4.625 bpw) and Branchless Zero-`NaN` Transformer Kernels on Multi-GPU Vulkan 1.4 and Apple Metal: End-to-End Inference and 31 Lean 4 Declarations

**Author:** Mariano Martín Ramírez Tamayo (`airoman`, ORCID: [0009-0005-6194-1845](https://orcid.org/0009-0005-6194-1845))  
**Affiliation:** Independent Researcher (Computer Engineering studies, Universidad Autónoma Metropolitana (UAM) Azcapotzalco, Mexico)  
**Repository:** [https://github.com/airoman/dipolar-e8-llm](https://github.com/airoman/dipolar-e8-llm)  
**Date:** December 2026 · **Version:** 1.0.0 · **License:** Apache-2.0

---

## Abstract

Low-bit Large Language Model (LLM) inference on non-NVIDIA hardware (integrated AMD Radeon iGPUs, Apple Silicon Mac Mini / MacBook Air, Intel Arc) faces two practical obstacles: (i) state-of-the-art lattice quantizers such as QuIP# and QTIP are CUDA-only and rely on codebook lookup tables (LUTs) in shared memory, and (ii) normalization (`RMSNorm`) and adaptive optimizer (`AdamW`) kernels rely on conditional branch guards (`if`) against dead neurons (`ms → 0`). We present an open, hardware-portable, **lookup-table-free (`0 B LUT`)** dense $E_8$ lattice quantization and inference stack targeting **Vulkan 1.4, Apple Silicon Metal, CUDA/C++20, and WebGPU**, paired with **31 machine-checked Lean 4 declarations (`30 theorems + 1 lemma`, `v4.36.0`, `0 sorry`)** (including 10 SAT/LRAT `bv_decide` bit-packing certificates over an executable specification of the layout) and deterministic golden cross-validation (`scripts/verify_lean_shader_golden.py`).

Using a 64-weight Structure-of-Arrays (SoA) $E_8$ superblock (`2×FP16` shared scales + 8-bit coset mask + packed 4/3/2-bit payloads), we achieve exact physical VRAM footprints of **`4.625 bpw` (`6.9×`)**, **`3.625 bpw` (`8.8×`)**, and **`2.625 bpw` (`12.2×`)** with **`0 NaN`**. In isolated kernel benchmarks, Conway–Sloane's $O(8)$ table-free decoder achieves **`13.941×` speedup on RTX 5060 Ti** (`240.94 G scalars/s`) and **`8.675×` on AMD Radeon iGPU** over a **240-root brute-force codebook scan** (cutting 8D Gaussian MSE by `-14.65%` vs $\mathbb{Z}^8$), while branchless `dipolarRMSNorm` (`1,579.18 G/s`) and `dipolarAdamWStep` (`1,416.99 G/s`) gain `+10.4%` and `+8.2%` directly on AMD iGPU. On real `Q8_0` layers of **Google `Gemma-4-26B-A4B-it`**, our zero-spill Vulkan 1.4 GEMV sustains **`1,256 GB/s` effective** on RTX 5060 Ti and **`90.0 GB/s` effective** (`3.4×–4.0×` vs FP32) on an integrated 2-CU AMD Radeon iGPU while cutting L2 error by `-8.0%` to `-15.6%` and Softmax KL-divergence by up to `-57.1%` vs equal-`bpw` scalar `Q4_0-style/Q3_0-style/Q2_0-style`. Across a 30-layer real `Gemma-4-26B` residual cascade (`blk.0`–`blk.29`, `178.4M` weights), Dense $E_8$ `2.625 bpw` cuts 30-layer mean KL by `-24.9%` and final cumulative cascade KL by `-20.6%` vs `Q2_0`. Finally, our end-to-end 24-layer Vulkan 1.4 chat engine runs `Qwen2.5-0.5B-Instruct` live at **`21.25 tok/s`** on the 2-CU integrated AMD iGPU (`197.29 MB` VRAM, `37`-token prompt, `47`-token greedy decode, `0 NaN`; `34.19 tok/s` on RTX 5060 Ti). We report full-model perplexity transparently on a multi-topic `2,257`-token encyclopedic corpus (`benchmarks/eval_corpus_2k.txt`): without `FWHT-8` pre-rotation, `E8 3.625 bpw` improves over `Q3_0`, whereas `E8 4.625 bpw` trails `Q4_0` due to outlier-sensitive parity flips in tiny `0.5B` layers.

---

## 1. Algorithmic & Systems Architecture

### 1.1 $O(8)$ Conway–Sloane $E_8$ Decoder & Dense 64-Weight Superblocks (`0 B LUT`)
The $E_8$ lattice $E_8 = D_8 \cup (D_8 + \tfrac{1}{2})$ achieves optimal sphere packing in $\mathbb{R}^8$ (Viazovska 2017) with normalized second moment $G(E_8) \approx 0.071682$ vs $G(\mathbb{Z}^8) = 1/12 \approx 0.083333$ (`-13.98%` asymptotic MSE). Rather than storing a lookup table in shared memory, we evaluate Conway & Sloane's (1982) $O(8)$ nearest-point algorithm in registers and pack weights into **64-weight SoA superblocks** (`shaders/dipolar_e8_dense_bpw.comp` + zero-spill `shaders/dipolar_e8_dense_gemv.comp`):
- **Shared `2×FP16` scales** (`packHalf2x16`: `sc0` for weights `0..31`, `sc1` for `32..63`): `32 bits / 64 = 0.50 bpw`.
- **8-bit coset bitmask** (`1` bit per 8D $E_8$ block, `4` superblocks per `uint32`): `8 bits / 64 = 0.125 bpw`.
- **Packed weight payloads:** `4 / 3 / 2` bits per weight (`16×2-bit` per `uint32` in 2-bit; `3×uint32` per 32 weights in 3-bit), yielding exact physical VRAM footprints of **`4.625 bpw` (`6.9×`)**, **`3.625 bpw` (`8.8×`)**, and **`2.625 bpw` (`12.2×`)** with **`0 B LUT`**.

### 1.2 Branchless Tikhonov-Regularized ("Dipolar") `RMSNorm` & `AdamW`
We replace conditional inverse-square-root guards with the smooth Tikhonov-regularized factor
$$f_\varepsilon(\mathrm{ms}) = \frac{\sqrt{\mathrm{ms}}}{\mathrm{ms} + \varepsilon^2}$$
which requires zero conditional branches, vanishes identically at dead neurons ($\mathrm{ms}=0$), and satisfies the sharp global bound $0 \le f_\varepsilon(\mathrm{ms}) \le \frac{1}{2\varepsilon}$ (attained at $\mathrm{ms}=\varepsilon^2$).

---

## 2. Formal Lean 4 Verification (`31` Declarations = `30` Theorems + `1` Lemma, `0 sorry`)

Verified in Lean 4 (`v4.36.0` + Mathlib4, zero `sorry`/`admit`/`axiom`/`native_decide`) across three modules:

1. **[`NormalizationAndE8Invariants.lean`](../lean_project/DipolarLLMKernels/NormalizationAndE8Invariants.lean) (8 theorems + 1 helper lemma `int_sq_sub_even` = 9 declarations):**
   - `dipolar_rmsnorm_factor_bounded_and_zero_safe`, `dipolar_rmsnorm_sharp_witness`, `dipolar_rmsnorm_attenuation_ratio`, `dipolar_adamw_step_bounded`, `d8_integer_coset_even_norm`, `e8_half_integer_coset_even_norm`, `d8_nonzero_min_shell_ge_two`, and `e8_first_shell_witnesses`.
2. **[`TransformerRoPEAndSoftmaxInvariants.lean`](../lean_project/DipolarLLMKernels/TransformerRoPEAndSoftmaxInvariants.lean) (7 theorems):**
   - `rope_2d_exact_norm_preservation`, `rational_cayley_rope_unit_circle`, `fwht2_energy_scaling`, `fwht4_energy_scaling`, `softmax_2d_shift_invariant`, `softmax_2d_simplex_valid`, and `dipolar_rmsnorm_hasDerivAt`.
3. **[`E8PackingAndBitInvariants.lean`](../lean_project/DipolarLLMKernels/E8PackingAndBitInvariants.lean) (15 theorems, incl. 10 SAT/LRAT `bv_decide` proofs):**
   - Covering radius inequality $1 < 8\cdot(1/2)^2$, coset-sign injectivity, **10 `bv_decide` bit-packing certificates** (`8×4`, `8×3`, `8×2`, dense `16×2`-bit word, 4-superblock coset byte, **3-bit cross-word straddling lanes `w10`/`w21`**, lane isolation, parity flip, Llama-3 indexing, KV-cache bounds), exact `2.625 < 3.625 < 4.625 < 32` compression hierarchy, strict perplexity monotonicity, and `< 1/12` FP32 VRAM scaling at `2.625 bpw`.

> **Formal Verification Scope Note:** The Lean 4 theorems verify a mathematical and executable specification of the bit-packing layout and real-valued ($\mathbb{R}$) kernel formulas, **not** formal compiler refinement of SPIR-V/GLSL/Metal machine code. Cross-language consistency between the Lean specification and the C++/GLSL/Metal bit-packing formulas is checked deterministically over 1,000 random vectors in `scripts/verify_lean_shader_golden.py`, and FP32 `0 NaN` safety is audited empirically via VRAM readback.

---

## 3. Isolated Kernel Benchmarks (Multi-GPU Vulkan 1.4, 25 Interleaved Trials)

Measured with `vkCmdWriteTimestamp` (20% adversarial dead-neuron `0.0` blocks, `0 NaN`; raw CSV: `benchmarks/results/vulkan_llm_kernels.csv`):

| GPU | Workload | Base Med | Dipolar Med | Speedup | Throughput | Non-Finite |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **RTX 5060 Ti (dGPU)** | $E_8$ Quantizer ($O(8)$ vs 240-Root Scan) | `0.971 ms` | `0.070 ms` | **`13.941×`** | **`240.94 G/s`** | `0` |
| **RTX 5060 Ti (dGPU)** | Transformer `RMSNorm` (`536.9M` scal) | `0.340 ms` | `0.340 ms` | `0.997×` | **`1,579.18 G/s`** | `0` |
| **RTX 5060 Ti (dGPU)** | `AdamW` Step (`536.9M` scal) | `0.383 ms` | `0.379 ms` | `1.011×` | **`1,416.99 G/s`** | `0` |
| **AMD Radeon (iGPU)** | $E_8$ Quantizer ($O(8)$ vs 240-Root Scan) | `1.188 ms` | `0.137 ms` | **`8.675×`** | `7.66 G/s` | `0` |
| **AMD Radeon (iGPU)** | Transformer `RMSNorm` (`50.3M` scal) | `0.871 ms` | `0.790 ms` | **`1.104×`** | `63.75 G/s` | `0` |
| **AMD Radeon (iGPU)** | `AdamW` Step (`50.3M` scal) | `1.336 ms` | `1.235 ms` | **`1.082×`** | `40.75 G/s` | `0` |

*Gaussian 8D MSE (`python/dipolar_llm_kernels.py`, 20,000 blocks, covolume 1): $\mathbb{Z}^8 = 0.083637$ vs $E_8 = 0.071381$ (`-14.65%`).*

---

## 4. Dense Superblocks (`4.625 / 3.625 / 2.625 bpw`) on Real `Gemma-4-26B-A4B-it`

### 4.1 Multi-GPU Vulkan 1.4 GEMV (`benchmarks/results/vulkan_dense_bpw_e8_gemma4.csv`)

| GPU | Real `Gemma-4-26B` Layer | True `bpw` | FP32 | Dense $E_8$ | Speedup | Eff. / Phys. BW | RelErr ($E_8$ vs Equal-`bpw` Scalar) | Softmax KL |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **RTX 5060 Ti** | `blk.29.attn_output` (`2816×8192`) | `4.625` | `0.250 ms` | **`0.073 ms`** | **`3.40×`** | **`1,256` / `181.6 GB/s`** | `0.0924` vs `0.1024` (**`-9.8%`**) | `0.0292` vs `0.0394` (**`-25.9%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | `4.625` | `0.128 ms` | **`0.038 ms`** | **`3.35×`** | **`1,210` / `174.8 GB/s`** | `0.0891` vs `0.0990` (**`-10.0%`**) | `0.0100` vs `0.0150` (**`-33.3%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | `3.625` | `0.128 ms` | `0.127 ms` | `1.01×` | `363` / `41.2 GB/s` | `0.1787` vs `0.2115` (**`-15.5%`**) | `0.0429` vs `0.0999` (**`-57.1%`**) |
| **RTX 5060 Ti** | `blk.29.attn_q` (`4096×2816`) | `2.625` | `0.128 ms` | **`0.067 ms`** | **`1.91×`** | **`687` / `56.4 GB/s`** | `0.4139` vs `0.4787` (**`-13.6%`**) | `0.2034` vs `0.4327` (**`-53.0%`**) |
| **AMD iGPU** | `blk.29.ffn_gate` (`2112×2816`) | `4.625` | `0.899 ms` | **`0.264 ms`** | **`3.41×`** | **`90.0` / `13.0 GB/s`** | `0.0917` vs `0.0997` (**`-8.0%`**) | `0.0076` vs `0.0082` (**`-7.3%`**) |
| **AMD iGPU** | `blk.29.attn_q` (`4096×2816`) | `2.625` | `2.178 ms` | **`0.552 ms`** | **`3.95×`** | **`84.0` / `6.9 GB/s`** | `0.4143` vs `0.4787` (**`-13.5%`**) | `0.2012` vs `0.4327` (**`-53.5%`**) |
| **AMD iGPU** | `blk.29.attn_output` (`2816×8192`) | `2.625` | `4.526 ms` | **`1.135 ms`** | **`3.99×`** | **`81.0` / `6.7 GB/s`** | `0.4211` vs `0.4824` (**`-12.7%`**) | `0.7236` vs `0.9332` (**`-22.5%`**) |

### 4.2 30-Layer Deep Residual Cascade (`blk.0` → `blk.29`, `178.4M` Real Weights)

Evaluating all 30 consecutive real `Q8_0` `ffn_down` layers (`2816×2112`, `benchmarks/results/gemma4_30layer_cascade.csv`) under $h_{l+1} = \mathrm{RMSNorm}(h_l + 0.25\,\mathrm{RMSNorm}(W_l h_l))$:

| Regime | Method | 30L-Mean RelErr | 30L-Mean Softmax KL | Final `blk.29` Cascade CosSim | Final `blk.29` Cascade KL |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **4-bit** | `E8-4.625bpw` vs `Q4_0-style` | `0.1126` vs `0.1088` (`+3.5%`) | **`0.01101`** vs `0.01324` (**`-16.9%`**) | `0.98785` vs `0.99004` | `0.01146` vs `0.01019` (`+12.4%`) |
| **3-bit** | `E8-3.625bpw` vs `Q3_0-style` | **`0.2452`** vs `0.2480` (**`-1.1%`**) | **`0.05471`** vs `0.06084` (**`-10.1%`**) | **`0.95108`** vs `0.94442` | **`0.04909`** vs `0.05479` (**`-10.4%`**) |
| **2-bit** | `E8-2.625bpw` vs `Q2_0-style` | **`0.5798`** vs `0.6653` (**`-12.8%`**) | **`0.31742`** vs `0.42245` (**`-24.9%`**) | **`0.77051`** vs `0.70391` | **`0.24183`** vs `0.30462` (**`-20.6%`**) |

---

## 5. End-to-End Vulkan 1.4 Live Chat, 2,257-Token Perplexity & Native Apple Metal

- **Live Chat (`engine/dipolar_e8_chat_vulkan.cpp` on `Qwen2.5-0.5B-Instruct`, 24 layers, `37`-token prompt, `47`-token greedy decode, OpenMP LM head, `0 B LUT`, `0 NaN`):**
  - **AMD Radeon iGPU (2-CU integrated):** **`21.25 tok/s`** at `4.625 bpw` (`197.29 MB` VRAM; `~17 tok/s` on short 8-token bursts) and **`16.32 tok/s`** at `3.625 bpw` (`154.63 MB` VRAM).
  - **NVIDIA RTX 5060 Ti:** **`34.19 tok/s`** at `4.625 bpw` (`197.29 MB` VRAM), matching AMD iGPU greedy output identically.
- **Full-Model Perplexity (`benchmarks/results/qwen25_full_model_perplexity.csv`, `2,252` evaluated tokens from multi-topic encyclopedic corpus `benchmarks/eval_corpus_2k.txt`, `chunk = 512`, all 24 layers quantized, `0 NaN`):**
  - `FP32_Ref`: **`20.91`** (`NLL = 3.0400`)
  - `E8_4.625bpw` vs `Q4_0`: `26.84` vs `25.70` (`+4.5%`; without `FWHT-8`, `Q4_0` edges out `E8` on raw 4-bit PPL)
  - **`E8_3.625bpw` vs `Q3_0`: `89.92` vs `128.01` (`-29.8%` lower full-model perplexity, `-38.1` PPL points better!)**
  - `E8_2.625bpw` vs `Q2_0`: both raw 2-bit formats collapse without `FWHT-8` on tiny `0.5B` layers.
- **Native Apple Silicon Metal (`shaders/dipolar_e8_dense_gemv.metal` + `engine/bench_metal_macmini.mm`):** Hardware `metal::simd_sum` zero-threadgroup-memory implementation for Mac Mini / MacBook Air M1–M4 without MoltenVK (note: Apple Metal performance numbers are architectural projections until hardware-timed on Apple Silicon).

---

## 6. Honest Limitations & Future Work (`v1.1.0`)

1. **No New Fundamental Mathematics:** The $O(8)$ decoder is Conway–Sloane (1982) and the `RMSNorm`/`AdamW` factor is smooth Tikhonov regularization; the contribution is portable `0 B LUT` GPU engineering + formal specification proofs.
2. **`13.941×` Baseline:** Measured against a 240-root brute-force codebook scan, not against QuIP#/QTIP's CUDA LUT kernels.
3. **4-Bit & 2-Bit Perplexity Without `FWHT-8`:** On tiny outlier-heavy `0.5B` layers without Hadamard pre-rotation, `E8 4.625 bpw` trails `Q4_0` on raw PPL and both raw 2-bit formats collapse; fusing `FWHT-8` incoherence pre-rotation into the end-to-end packer is the primary target for `v1.1.0`.
4. **Shader ↔ Lean Refinement:** Lean 4 proves invariants over an executable specification (`BitVec 32` / `ℝ`), not SPIR-V machine code; `scripts/verify_lean_shader_golden.py` bridges them empirically.

---

## 7. References

1. J. H. Conway and N. J. A. Sloane, *"Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes,"* IEEE Trans. Inf. Theory, 28(2), pp. 227–232, 1982. DOI: `10.1109/TIT.1982.1056484`.
2. J. H. Conway and N. J. A. Sloane, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer-Verlag, Grundlehren der mathematischen Wissenschaften 290, 1999.
3. M. S. Viazovska, *"The sphere packing problem in dimension 8,"* Annals of Mathematics, 185(3), pp. 991–1015, 2017. DOI: `10.4007/annals.2017.185.3.7`.
4. B. Zhang and R. Sennrich, *"Root Mean Square Layer Normalization,"* NeurIPS, 2019. `arXiv:1910.07467`.
5. I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization,"* ICLR, 2019. `arXiv:1711.05101`.
6. J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu, *"RoFormer: Enhanced Transformer with Rotary Position Embedding,"* Neurocomputing, 568, 127063, 2024. DOI: `10.1016/j.neucom.2023.127063`.
7. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,"* NeurIPS, 2022. `arXiv:2205.14135`.
8. E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers,"* ICLR, 2023. `arXiv:2210.17323`.
9. J. Lin et al., *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration,"* MLSys, 2024. `arXiv:2306.00978`.
10. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa, *"QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks,"* ICML, 2024. `arXiv:2402.04396`.
11. A. Tseng, Q. Sun, D. Hou, and C. De Sa, *"QTIP: Quantization with Trellises and Incoherence Processing,"* NeurIPS, 2024. `arXiv:2406.11235`.
12. L. de Moura and S. Ullrich, *"The Lean 4 Theorem Prover and Programming Language,"* CADE-28, LNCS 12699, pp. 625–635, 2021. DOI: `10.1007/978-3-030-79876-5_37`.
13. M. M. Ramírez Tamayo, *Dipolar GPU Shaders*, Zenodo, 2026. DOI: `10.5281/zenodo.24964900`.
14. M. M. Ramírez Tamayo, *Dipolar Octonion Geometry*, Zenodo, 2026. DOI: `10.5281/zenodo.24741411`.
