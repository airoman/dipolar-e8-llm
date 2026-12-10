# Cuantización Densa en Retículo $E_8$ Sin Tablas (2.625–4.625 bpw) y Kernels Transformer Cero-`NaN` en Multi-GPU Vulkan 1.4 y Apple Metal: Inferencia End-to-End y 31 Declaraciones en Lean 4

**Autor:** Mariano Martín Ramírez Tamayo (`airoman`, ORCID: [0009-0005-6194-1845](https://orcid.org/0009-0005-6194-1845))  
**Afiliación:** Investigador Independiente (estudios de Ingeniería en Computación, Universidad Autónoma Metropolitana (UAM) Azcapotzalco, México)  
**Repositorio:** [https://github.com/airoman/dipolar-e8-llm](https://github.com/airoman/dipolar-e8-llm)  
**Fecha:** Diciembre 2026 · **Versión:** 1.0.0 · **Licencia:** Apache-2.0

---

## Resumen

La inferencia de Modelos de Lenguaje Grandes (LLMs) a bajos bits en hardware distinto a NVIDIA (iGPUs AMD Radeon integradas, Apple Silicon Mac Mini / MacBook Air, Intel Arc) enfrenta dos barreras prácticas: (i) los cuantizadores en retículos del estado del arte (`QuIP#`, `QTIP`) son exclusivos de CUDA y dependen de tablas *codebook* (LUT) en memoria compartida, y (ii) los *kernels* `RMSNorm` y `AdamW` protegen neuronas muertas (`ms → 0`) mediante ramas condicionales (`if`). Presentamos una pila abierta, portable y **sin tablas de búsqueda (`0 B LUT`)** de cuantización e inferencia densa en retículo $E_8$ para **Vulkan 1.4, Apple Silicon Metal, CUDA/C++20 y WebGPU**, respaldada por **31 declaraciones verificadas en Lean 4 (`30 teoremas + 1 lema`, `v4.36.0`, `0 sorry`)** (incluyendo 10 certificados SAT/LRAT `bv_decide` sobre la especificación ejecutable del formato) y validación dorada determinista (`scripts/verify_lean_shader_golden.py`).

Mediante superbloques $E_8$ SoA de 64 pesos (`2×FP16` escalas compartidas + máscara de coset de 8 bits + pesos de 4/3/2 bits), logramos compresión física real en VRAM de **`4.625 bpw` (`6.9×`)**, **`3.625 bpw` (`8.8×`)** y **`2.625 bpw` (`12.2×`)** con **`0 NaN`**. En *kernels* aislados, el decodificador $O(8)$ sin tablas de Conway–Sloane logra **`13.941×` en RTX 5060 Ti** (`240.94 G escalares/s`) y **`8.675×` en AMD Radeon iGPU** frente a un **escaneo bruto de 240 raíces** (`-14.65%` MSE en bloques Gaussianos 8D), mientras `dipolarRMSNorm` (`1,579.18 G/s`) y `dipolarAdamWStep` (`1,416.99 G/s`) ganan `+10.4%` y `+8.2%` directamente en iGPU AMD. Sobre capas reales `Q8_0` de **`Gemma-4-26B-A4B-it`**, nuestro GEMV Vulkan 1.4 sostiene **`1,256 GB/s` efectivos** en RTX 5060 Ti y **`90.0 GB/s`** (`3.4×–4.0×` vs FP32) en iGPU AMD de 2 CUs, reduciendo el error L2 entre `-8.0%` y `-15.6%` y la KL de Softmax hasta `-57.1%` frente a `Q4_0-style/Q3_0-style/Q2_0-style`. En una cascada profunda de 30 capas reales (`blk.0`–`blk.29`, `178.4M` pesos), $E_8$ `2.625 bpw` reduce la KL media en `-24.9%` y la KL acumulada final en `-20.6%` frente a `Q2_0`. Finalmente, nuestro motor end-to-end en Vulkan 1.4 ejecuta chat en vivo de `Qwen2.5-0.5B-Instruct` a **`21.25 tok/s`** en la iGPU AMD de 2 CUs (`197.29 MB` VRAM, prompt `37` tokens, generación greedy `47` tokens, `0 NaN`; `34.19 tok/s` en RTX 5060 Ti) y reporta con transparencia la perplejidad de modelo completo sobre un corpus enciclopédico diverso de `2,257` tokens (`benchmarks/eval_corpus_2k.txt`).

---

## 1. Arquitectura de Superbloques Densos $E_8$ (`0 B LUT`) y Estabilización sin Ramas

- **Superbloques SoA de 64 pesos (`dipolar_e8_dense_bpw.comp` + `dipolar_e8_dense_gemv.comp`):** `2×FP16` escalas compartidas (`0.50 bpw`) + máscara de coset de 8 bits (`0.125 bpw`) + pesos densos de `4 / 3 / 2` bits (`16×2-bit` por `uint32` en 2-bit; `3×uint32` por 32 pesos en 3-bit), logrando exactamente **`4.625 / 3.625 / 2.625 bpw`** con `0 B LUT`.
- **Estabilizador de Tikhonov ("dipolar") sin ramas:** $f_\varepsilon(\mathrm{ms}) = \frac{\sqrt{\mathrm{ms}}}{\mathrm{ms} + \varepsilon^2} \in [0, \frac{1}{2\varepsilon}]$, exactamente `0` en neuronas muertas ($\mathrm{ms}=0$) y sin ramas condicionales.

---

## 2. Verificación Formal en Lean 4 (`31` Declaraciones = `30` Teoremas + `1` Lema, `0 sorry`)

1. **[`NormalizationAndE8Invariants.lean`](../lean_project/DipolarLLMKernels/NormalizationAndE8Invariants.lean) (8 teoremas + 1 lema `int_sq_sub_even` = 9 declaraciones):** Cota global $\frac{1}{2\varepsilon}$ con testigo en $\mathrm{ms}=\varepsilon^2$, `dipolarAdamWStep` acotado, paridad de $D_8$/$E_8$ y capa mínima $\ge 2$.
2. **[`TransformerRoPEAndSoftmaxInvariants.lean`](../lean_project/DipolarLLMKernels/TransformerRoPEAndSoftmaxInvariants.lean) (7 teoremas):** Isometría exacta RoPE 2D, RoPE racional de Cayley, conservación FWHT-2/4, invarianza de Softmax y `HasDerivAt` analítica.
3. **[`E8PackingAndBitInvariants.lean`](../lean_project/DipolarLLMKernels/E8PackingAndBitInvariants.lean) (15 teoremas, incl. 10 pruebas SAT/LRAT `bv_decide`):** Radio de recubrimiento $1 < 8(1/2)^2$, biyección coset-signo, empaquetado exacto `8×4`, `8×3`, `8×2`, `16×2`-bit, byte de coset, **carriles 3-bit en frontera de palabra (`w10`/`w21`)**, aislamiento de carril, paridad, indexación Llama-3, KV-cache, jerarquía `2.625 < 3.625 < 4.625 < 32`, monotonía de perplejidad y cota `< 1/12` de VRAM FP32 en `2.625 bpw`.

> **Alcance de la verificación:** Lean 4 certifica la especificación matemática/ejecutable del empaquetado (`BitVec 32` / `ℝ`), **no** un refinamiento formal de compilador SPIR-V/GLSL/Metal. La coherencia entre Lean y C++/GLSL/Metal se valida con 1,000 vectores aleatorios en `scripts/verify_lean_shader_golden.py`, y la ausencia de `NaN` en FP32 mediante lectura directa de VRAM.

---

## 3. Benchmarks Multi-GPU Vulkan 1.4, Cascada de 30 Capas y Chat End-to-End

- **Kernels aislados (`vulkan_llm_kernels.csv`, 25 ensayos, 20% neuronas muertas):** $E_8$ $O(8)$ logra **`13.941×`** en RTX 5060 Ti (`240.94 G/s`) y **`8.675×`** en AMD iGPU frente a escaneo bruto de 240 raíces (`-14.65%` MSE); `RMSNorm` (`1,579.18 G/s`) y `AdamW` (`1,416.99 G/s`) ganan `+10.4%` y `+8.2%` en iGPU AMD (`0 NaN`).
- **Capas reales `Gemma-4-26B-A4B` (`vulkan_dense_bpw_e8_gemma4.csv`):** RTX 5060 Ti alcanza **`1,256 GB/s` efectivos** (`4.625 bpw`, `-9.8%` RelErr, `-25.9%` KL); AMD iGPU alcanza **`90.0 GB/s`** (`4.625 bpw`) y **`84.0 GB/s`** (`2.625 bpw`, `-13.5%` RelErr, `-53.5%` KL).
- **Cascada profunda de 30 capas (`gemma4_30layer_cascade.csv`, `178.4M` pesos):** `E8 2.625 bpw` reduce la KL media en **`-24.9%`** y la KL acumulada final en **`-20.6%`** (`CosSim 0.7705` vs `0.7039` en `Q2_0`); `E8 3.625 bpw` gana en todas las métricas (`-10.4%` KL acumulada).
- **Chat en vivo (`Qwen2.5-0.5B-Instruct`, 24 capas, prompt `37` tokens, decode greedy `47` tokens, LM-head OpenMP, `0 NaN`):** **`21.25 tok/s`** en AMD iGPU de 2 CUs (`197.29 MB` VRAM; `~17 tok/s` en ráfagas cortas de 8 tokens), **`16.32 tok/s`** en `3.625 bpw` (`154.63 MB`), y **`34.19 tok/s`** en RTX 5060 Ti.
- **Perplejidad de modelo completo (`qwen25_full_model_perplexity.csv`, `2,252` tokens evaluados del corpus enciclopédico diverso `benchmarks/eval_corpus_2k.txt`, ventana `512`, las 24 capas cuantizadas, `0 NaN`):**
  - `FP32_Ref`: **`20.91`** (`NLL = 3.0400`)
  - `E8_4.625bpw` vs `Q4_0`: `26.84` vs `25.70` (`+4.5%`; sin `FWHT-8`, `Q4_0` supera ligeramente a `E8` en 4-bit)
  - **`E8_3.625bpw` vs `Q3_0`: `89.92` vs `128.01` (`-29.8%` menor perplejidad de modelo completo, `-38.1` puntos PPL!)**
  - `E8_2.625bpw` vs `Q2_0`: ambos colapsan en 2-bit puro sin `FWHT-8` en capas diminutas `0.5B`.
- **Apple Silicon Metal nativo (`shaders/dipolar_e8_dense_gemv.metal` + `engine/bench_metal_macmini.mm`):** Implementación con `metal::simd_sum` sin MoltenVK (las cifras de Apple Silicon son proyecciones por ancho de banda pendientes de medición directa en Mac).

---

## 4. Limitaciones Honestas y Trabajo Futuro (`v1.1.0`)

1. **Sin matemática fundamental nueva:** El decodificador $O(8)$ es Conway–Sloane (1982) y el estabilizador es regularización de Tikhonov; el aporte es ingeniería GPU portable (`0 B LUT`) + especificación formal verificada.
2. **Base del `13.941×`:** Medido contra escaneo bruto de 240 raíces, no contra el decodificador LUT CUDA de `QuIP#`/`QTIP`.
3. **Perplejidad sin `FWHT-8`:** En capas `0.5B` con *outliers* extremos sin pre-rotación de Hadamard, `E8 4.625 bpw` pierde frente a `Q4_0` en PPL y ambos 2-bit puros colapsan; fusionar `FWHT-8` en el empaquetador es la prioridad de `v1.1.0`.

---

## 5. Referencias

1. J. H. Conway y N. J. A. Sloane, *"Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes,"* IEEE Trans. Inf. Theory, 28(2), pp. 227–232, 1982. DOI: `10.1109/TIT.1982.1056484`.
2. J. H. Conway y N. J. A. Sloane, *Sphere Packings, Lattices and Groups*, 3.ª ed., Springer-Verlag, 1999.
3. M. S. Viazovska, *"The sphere packing problem in dimension 8,"* Annals of Mathematics, 185(3), pp. 991–1015, 2017. DOI: `10.4007/annals.2017.185.3.7`.
4. B. Zhang y R. Sennrich, *"Root Mean Square Layer Normalization,"* NeurIPS, 2019. `arXiv:1910.07467`.
5. I. Loshchilov y F. Hutter, *"Decoupled Weight Decay Regularization,"* ICLR, 2019. `arXiv:1711.05101`.
6. J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo y Y. Liu, *"RoFormer: Enhanced Transformer with Rotary Position Embedding,"* Neurocomputing, 568, 127063, 2024. DOI: `10.1016/j.neucom.2023.127063`.
7. T. Dao, D. Y. Fu, S. Ermon, A. Rudra y C. Ré, *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,"* NeurIPS, 2022. `arXiv:2205.14135`.
8. E. Frantar, S. Ashkboos, T. Hoefler y D. Alistarh, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers,"* ICLR, 2023. `arXiv:2210.17323`.
9. J. Lin et al., *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration,"* MLSys, 2024. `arXiv:2306.00978`.
10. A. Tseng, J. Chee, Q. Sun, V. Kuleshov y C. De Sa, *"QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks,"* ICML, 2024. `arXiv:2402.04396`.
11. A. Tseng, Q. Sun, D. Hou y C. De Sa, *"QTIP: Quantization with Trellises and Incoherence Processing,"* NeurIPS, 2024. `arXiv:2406.11235`.
12. L. de Moura y S. Ullrich, *"The Lean 4 Theorem Prover and Programming Language,"* CADE-28, LNCS 12699, pp. 625–635, 2021. DOI: `10.1007/978-3-030-79876-5_37`.
13. M. M. Ramírez Tamayo, *Dipolar GPU Shaders*, Zenodo, 2026. DOI: `10.5281/zenodo.24964900`.
14. M. M. Ramírez Tamayo, *Dipolar Octonion Geometry*, Zenodo, 2026. DOI: `10.5281/zenodo.24741411`.
