# Reproducibility Guide (`dipolar-e8-llm` v1.0.0)

Every headline number in `README.md` and `benchmarks/results/index.json` can be reproduced independently with the 6 commands below.

| Step | Command | Prerequisites | Approx. Time | Exact Expected Output |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `python dipolar_llm.py doctor` | Python 3.9+ | `< 2 s` | Prints OS, compiler, Vulkan SDK, `dipolar_e8_dense_gemv.spv` SHA-256, `Lean 4 Decls: 31 (30 theorems + 1 lemma)`, `[Doctor] PASS` |
| **2** | `python python/dipolar_llm_kernels.py` | Python 3.9+ (zero deps) | `~3 s` | `Scalar Z^8 MSE: 0.083637` vs `E8 MSE: 0.071381 (-14.65% MSE)`, `Non-Finite: 0` |
| **3** | `python dipolar_llm.py verify --no-lean` | Python 3.9+ | `< 2 s` | `Declarations: 31 (30 theorems + 1 lemma) \| forbidden tokens: 0` + `[Cross-Lang Check] PASS: Lean 4 <-> GLSL <-> Metal <-> C++` |
| **4** | `g++ -O3 -fopenmp -std=c++20 engine/dipolar_e8_chat_vulkan.cpp -lvulkan -o chat && ./chat --selftest` | Vulkan SDK + C++20 compiler | `~5 s` | `[Selftest] Dense E8 4-bit (64x128) \| CosSim>=0.990 \| NaN=0`, `3-bit \| CosSim>=0.960 \| NaN=0`, `[Selftest] PASS` |
| **5** | `ollama pull qwen2.5:0.5b-instruct-q8_0 && dipolar-llm chat --gpu 1 --bits 4` | Ollama + Vulkan GPU | `~10 s` | Active Weight VRAM: `197.29 MB (0 B LUT)`, coherent 47-token response, `Non-Finite: 0` (`~17–21.25 tok/s` on 2-CU AMD iGPU; `~34 tok/s` on RTX 5060 Ti) |
| **6** | `dipolar-llm ppl --corpus benchmarks/eval_corpus_2k.txt` | Ollama (`qwen2.5:0.5b-instruct-q8_0`) | `~8 min` (CPU OpenMP) | `2,257 tokens (2,252 evaluated predictions)`: `FP32 = 20.905`, `E8_4.625 = 26.843`, `Q4_0-style = 25.697`, `E8_3.625 = 89.916`, `Q3_0-style = 128.008 (-29.8%)`, `NaN = 0` |

## Full Lean 4 Proof Rebuild (Optional)
Requires Lean 4 (`v4.36.0`) and `lake`:
```bash
cd lean_project && lake build
```
Expected result: `0` errors, `0` warnings, `0` occurrences of `sorry`, `admit`, `axiom`, or `native_decide`.
