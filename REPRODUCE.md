# Reproducibility Guide (`dipolar-e8-llm` v1.3.0)

Every headline number in `README.md`, `benchmarks/results/index.json`, `qwen25_full_model_perplexity.csv`, and `qwen25_llamacpp_external_ppl.csv` can be reproduced independently with the commands below.

| Step | Command | Prerequisites | Approx. Time | Exact Expected Output |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `python dipolar_llm.py doctor` | Python 3.9+ | `< 2 s` | Prints OS, compiler, Vulkan SDK, `dipolar_e8_dense_gemv.spv` SHA-256, `Lean 4 Decls: 39 (38 theorems + 1 lemma)`, `[Doctor] PASS` |
| **2** | `python python/dipolar_llm_kernels.py` | Python 3.9+ (zero deps) | `~3 s` | `Scalar Z^8 MSE: 0.083637` vs `E8 MSE: 0.071381 (-14.65% MSE)`, `Non-Finite: 0` |
| **3** | `python dipolar_llm.py verify --no-lean && python scripts/test_openai_server_regression.py` | Python 3.9+ | `< 3 s` | `Declarations: 39 (38 theorems + 1 lemma) \| forbidden tokens: 0` + `[Cross-Lang Check] PASS` + `[ALL REGRESSION TESTS PASSED]` |
| **4** | `g++ -O3 -std=c++20 -pthread engine/dipolar_e8_resident_cli.cpp -lvulkan -o resident && ./resident --selftest && ./resident --gpu-selftest --gemv-spv shaders/dipolar_e8_dense_gemv.spv` | Vulkan SDK + C++20 compiler | `~5 s` | `FWHT-64 RHT involution max error = 1.788e-07`, live Vulkan GPU dispatch `CosSim=0.99888` (4-bit), `0.99100` (3-bit), `0.90522` (2-bit), `Max\|GPU-CPU\| < 1e-5`, `NaN=0`, `[GPU Selftest] PASS` |
| **5** | `ollama pull qwen2.5:0.5b-instruct-q8_0 && ./resident --gguf <blob> --gpu 0 --bits 4 --fwht 64 --max-tokens 64` | Ollama + Vulkan 1.1+ GPU | `~10 s` | Active VRAM: `272.61 MB` (incl. E8 LM-head, `0 B LUT`), `Non-Finite: 0`, `~214–325 tok/s` on RTX 5060 Ti (burst/length dependent) and `~24.0 tok/s` on 2-CU AMD iGPU |
| **6** | `dipolar-llm ppl --corpus benchmarks/eval_corpus_2k.txt` | Ollama (`qwen2.5:0.5b-instruct-q8_0`) | `~10 min` (CPU OpenMP) | `2,257 tokens (2,252 evaluated predictions)`: `FP32 = 20.905`, **`E8_FWHT64_4.625 = 24.144`**, `E8_Raw_4.625 = 26.843`, `Q4_0-style = 25.697`, **`E8_FWHT64_3.625 = 75.078`**, `E8_Raw_3.625 = 89.916`, `Q3_0-style = 128.008`, `NaN = 0` |
| **7** | `pwsh scripts/run_llamacpp_baseline.ps1` | Mainline `llama-quantize` + Q8_0 GGUF | `~8 min` | `llama.cpp_Q4_K_M = 21.690`, `llama.cpp_Q3_K_M = 23.917`, `llama.cpp_Q4_0_pure = 24.790`, `llama.cpp_IQ3_XXS = 25.423`, `llama.cpp_Q2_K = 27.261` |

## Apple Silicon Metal & OpenAI Server Verification (macOS)
```bash
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
    engine/dipolar_e8_chat_metal.mm -o dipolar_e8_chat_metal
./dipolar_e8_chat_metal --selftest --selftest-ops --metal shaders/dipolar_e8_dense_gemv.metal
dipolar-llm chat --bits 4 --interactive
dipolar-llm serve --bits 4 --ctx 4096 --port 8080
```

## Android ARM64 Vulkan 1.1+ APK Build
```bash
cd android && ./gradlew assembleDebug --no-daemon
# Produces android/app/build/outputs/apk/debug/app-debug.apk (~1.5 MB)
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push <model-q8_0.gguf> /sdcard/Android/data/com.dipolar.e8llm/files/model.gguf
```

## Full Lean 4 Proof Rebuild
Requires Lean 4 (`v4.36.0`) and `lake` (also executed in GitHub Actions CI):
```bash
cd lean_project && lake exe cache get && lake build DipolarLLMKernels
```
Expected result: `0` errors, `39` declarations (`38` theorems + `1` lemma), `0` occurrences of `sorry`, `admit`, `axiom`, or `native_decide`.
