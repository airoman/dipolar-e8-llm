/*
 * Dipolar E8 LLM v1.2.0 — Scenario B (1-Submit/Token GPU-Resident Vulkan 1.1+) CLI Runner
 *
 * Supports:
 *   --selftest        Deterministic FWHT-64 involution + Dense E8 4/3-bit GEMV accuracy check (0 NaN)
 *   --gguf <path>     Live 1-submit/token GPU-resident chat (Q8_0 or F32 GGUF; --fwht 64 or 0)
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

static std::vector<float> unpack_e8_ref(const dipolar::PackedE8& pm, bool use_fwht64) {
    std::vector<float> out((size_t)pm.M * pm.K);
    uint32_t sb_per_row = pm.K >> 6u;
    uint32_t words_per_sb = (pm.bits == 4) ? 8u : ((pm.bits == 3) ? 6u : 4u);
    int bias = (pm.bits == 4) ? 8 : ((pm.bits == 3) ? 4 : 2);
    for (uint32_t row = 0; row < pm.M; ++row) {
        float* dst = out.data() + (size_t)row * pm.K;
        uint32_t rbase = row * (sb_per_row * words_per_sb);
        for (uint32_t sb = 0; sb < sb_per_row; ++sb) {
            uint32_t gsb = row * sb_per_row + sb;
            float sc0 = dipolar::fp16_to_fp32((uint16_t)(pm.meta[gsb] & 0xFFFFu));
            float sc1 = dipolar::fp16_to_fp32((uint16_t)(pm.meta[gsb] >> 16u));
            uint32_t cmask = (pm.coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            uint32_t qv[64]{};
            if (pm.bits == 4u) {
                for (uint32_t b = 0; b < 8u; ++b) {
                    uint32_t pk = pm.data[rbase + b * sb_per_row + sb];
                    for (uint32_t i = 0; i < 8u; ++i) qv[b * 8u + i] = (pk >> (i * 4u)) & 0xFu;
                }
            } else if (pm.bits == 2u) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t pk = pm.data[rbase + w * sb_per_row + sb];
                    for (uint32_t i = 0; i < 16u; ++i) qv[w * 16u + i] = (pk >> (i * 2u)) & 3u;
                }
            } else {
                uint32_t w6[6];
                for (uint32_t w = 0; w < 6u; ++w) w6[w] = pm.data[rbase + w * sb_per_row + sb];
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t bp = i * 3u, wi = bp >> 5u, bo = bp & 31u;
                    uint32_t v = (w6[wi] >> bo);
                    if (bo > 29u) v |= (w6[wi + 1u] << (32u - bo));
                    qv[i] = v & 7u;
                }
            }
            float* block = dst + (size_t)sb * 64u;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t blk = i >> 3u;
                float sc = (blk < 4u) ? sc0 : sc1;
                float hoff = ((cmask & (1u << blk)) != 0u) ? 0.5f : 0.0f;
                block[i] = ((float)((int)qv[i] - bias) + hoff) * sc;
            }
            if (use_fwht64) {
                dipolar::fwht64_forward(block, 0ULL);
                for (uint32_t i = 0; i < 64u; ++i)
                    if ((dipolar::FWHT64_SIGN_MASK >> i) & 1ULL) block[i] = -block[i];
            }
        }
    }
    return out;
}

static int run_selftest() {
    const uint32_t M = 64, K = 128;
    std::vector<float> W(M * K), x(K), y_ref(M), y_q(M);
    for (uint32_t i = 0; i < M * K; ++i) W[i] = sinf((float)i * 0.137f) * 0.5f + cosf((float)i * 0.041f) * 0.3f;
    for (uint32_t r = 0; r < M; ++r) W[r * K + (r * 7u) % K] *= 8.0f;
    for (uint32_t i = 0; i < K; ++i) x[i] = cosf((float)i * 0.073f);
    for (uint32_t r = 0; r < M; ++r) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < K; ++j) acc += W[r * K + j] * x[j];
        y_ref[r] = acc;
    }

    // Verify FWHT-64 RHT exact involution
    std::vector<float> x_rt = x;
    for (uint32_t off = 0; off < K; off += 64u) {
        dipolar::fwht64_forward(x_rt.data() + off, dipolar::FWHT64_SIGN_MASK);
        dipolar::fwht64_forward(x_rt.data() + off, 0ULL);
        for (uint32_t i = 0; i < 64u; ++i)
            if ((dipolar::FWHT64_SIGN_MASK >> i) & 1ULL) x_rt[off + i] = -x_rt[off + i];
    }
    float max_err = 0.0f;
    for (uint32_t i = 0; i < K; ++i) max_err = std::max(max_err, fabsf(x_rt[i] - x[i]));
    printf("[Resident Selftest] FWHT-64 RHT involution max error = %.3e (max 1e-5)\n", max_err);
    if (max_err > 1e-5f) return 1;

    for (bool fw : {false, true}) {
        for (uint32_t bits : {4u, 3u}) {
            auto pm = dipolar::pack_dense_e8(W.data(), M, K, bits, fw);
            auto Wq = unpack_e8_ref(pm, fw);
            double dot = 0.0, nr = 0.0, nq = 0.0;
            int nf = 0;
            for (uint32_t r = 0; r < M; ++r) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < K; ++j) acc += Wq[r * K + j] * x[j];
                y_q[r] = acc;
                if (!std::isfinite(acc)) nf++;
                dot += (double)y_ref[r] * acc;
                nr += (double)y_ref[r] * y_ref[r];
                nq += (double)acc * acc;
            }
            double cos_sim = dot / (sqrt(nr * nq) + 1e-12);
            double min_cos = (bits == 4u) ? 0.990 : 0.940;
            printf("[Resident Selftest] Dense E8 %u-bit (FWHT=%2u, 64x128) | CosSim=%.5f (min %.3f) | NaN=%d\n",
                   bits, fw ? 64u : 0u, cos_sim, min_cos, nf);
            if (nf != 0 || cos_sim < min_cos) return 1;
        }
    }
    printf("[Resident Selftest] PASS: GPU-resident Dense E8 + FWHT-64 packer & reference GEMV verified!\n");
    return 0;
}

int main(int argc, char** argv) {
    std::string gguf, gemv_spv = "shaders/dipolar_e8_dense_gemv.spv", ops_spv = "shaders/dipolar_e8_transformer_ops.spv";
    std::string prompt = "Explain in two clear sentences how Vulkan compute lets integrated GPUs run local LLMs.";
    int gpu = 0, bits = 4, fwht = 64, max_toks = 64;
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--gemv-spv" && i + 1 < argc) gemv_spv = argv[++i];
        else if (a == "--ops-spv" && i + 1 < argc) ops_spv = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (a == "--bits" && i + 1 < argc) bits = atoi(argv[++i]);
        else if (a == "--fwht" && i + 1 < argc) fwht = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    }
    if (selftest) return run_selftest();
    if (fwht != 0 && fwht != 64) {
        fprintf(stderr, "ERROR: GPU-resident engine supports --fwht 64 or --fwht 0 (got --fwht %d).\n", fwht);
        return 1;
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
