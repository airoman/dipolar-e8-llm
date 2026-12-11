/*
 * Dipolar E8 LLM v1.2.0 — Scenario B (1-Submit/Token GPU-Resident Vulkan 1.1+) CLI Runner
 */
#include "dipolar_e8_gpu_resident.hpp"

static std::vector<uint32_t> read_spv(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open SPV: %s\n", p.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read((char*)code.data(), (std::streamsize)sz);
    return code;
}

int main(int argc, char** argv) {
    std::string gguf, gemv_spv = "shaders/dipolar_e8_dense_gemv.spv", ops_spv = "shaders/dipolar_e8_transformer_ops.spv";
    std::string prompt = "Explain in two clear sentences how Vulkan compute lets integrated GPUs run local LLMs.";
    int gpu = 0, bits = 4, fwht = 64, max_toks = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--gemv-spv" && i + 1 < argc) gemv_spv = argv[++i];
        else if (a == "--ops-spv" && i + 1 < argc) ops_spv = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (a == "--bits" && i + 1 < argc) bits = atoi(argv[++i]);
        else if (a == "--fwht" && i + 1 < argc) fwht = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    }
    dipolar::GpuResidentEngine eng;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!eng.init(gpu, read_spv(gemv_spv), read_spv(ops_spv), gguf, (uint32_t)bits, (uint32_t)fwht, 1024)) {
        fprintf(stderr, "Init failed!\n"); return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("[Scenario B — 1-Submit/Token GPU-Resident] GPU [%d]: %s | %d-bit E8 + FWHT-%d | VRAM: %.2f MB (incl. E8 LM-head, 0 B LUT) | Loaded in %.2fs\n",
           gpu, eng.gpu_name.c_str(), bits, fwht, (double)eng.total_vram_bytes / (1024.0 * 1024.0), load_s);
    printf("[Prompt] %s\n[Response] ", prompt.c_str()); fflush(stdout);

    double pp_tps = 0, tg_tps = 0; int gen_n = 0; uint32_t nan_c = 0;
    eng.generate(prompt, max_toks, [](const std::string& piece) {
        printf("%s", piece.c_str()); fflush(stdout);
    }, pp_tps, tg_tps, gen_n, nan_c);

    printf("\n\n[Stats] GPU: %s | 1-Submit/Tok | Prefill: %.1f tok/s | Decode: %d tok @ %.2f tok/s | Non-Finite: %u\n",
           eng.gpu_name.c_str(), pp_tps, gen_n, tg_tps, nan_c);
    eng.destroy();
    return 0;
}
