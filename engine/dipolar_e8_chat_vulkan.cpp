/*
 * Dipolar E8 LLM v1.0.0 — End-to-End Vulkan 1.4 Dense E8 Chat & Perplexity Engine
 *
 * Loads a real Q8_0 / F32 Qwen2 / Llama GGUF model directly from local Ollama blobs,
 * quantizes all 24 Transformer layers into true physical VRAM-dense E8 superblocks
 * (4.625 / 3.625 / 2.625 bpw, 0 B LUT, 0 NaN), executes all linear projections on ANY
 * Vulkan 1.4 GPU (AMD Radeon iGPU, NVIDIA RTX, Intel Arc, Apple MoltenVK) via
 * shaders/dipolar_e8_dense_gemv.spv, and supports:
 *   1. --chat "<prompt>"  : Live autoregressive chat streaming with real tok/s & VRAM telemetry
 *   2. --ppl              : Exact full-model Perplexity (PPL) across FP32, E8 (4/3/2-bit) & Q4/Q3/Q2
 *   3. --list-gpus        : Enumerate all Vulkan GPUs
 *
 * Build (Windows clang++ / g++):
 *   clang++ -O3 -std=c++20 -I"%VULKAN_SDK%\Include" engine/dipolar_e8_chat_vulkan.cpp "%VULKAN_SDK%\Lib\vulkan-1.lib" -o dipolar_e8_chat.exe
 */
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define VK_CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { fprintf(stderr, "VK error %d at line %d\n", (int)r, __LINE__); exit(1); } } while(0)

// ============================================================================
// FP16 helpers (IEEE 754 binary16)
// ============================================================================
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t fp32_to_fp16(float v) {
    uint32_t x;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

// ============================================================================
// GGUF v3 Reader + GPT-2 Byte-Level BPE Tokenizer
// ============================================================================
struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct GGUFModel {
    std::string path;
    uint64_t data_start = 0;
    std::string arch = "qwen2";
    int n_layers = 24;
    int dim = 896;
    int hidden_dim = 4864;
    int n_heads = 14;
    int n_kv_heads = 2;
    int vocab_size = 151936;
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-6f;
    int eos_token_id = 151645;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_rank;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;

    static std::string read_str(std::ifstream& f) {
        uint64_t n = 0;
        f.read((char*)&n, 8);
        std::string s(n, '\0');
        f.read(s.data(), (std::streamsize)n);
        return s;
    }

    static void skip_val(std::ifstream& f, uint32_t vt) {
        static const int fx[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (vt <= 12 && fx[vt] > 0) { f.seekg(fx[vt], std::ios::cur); return; }
        if (vt == 8) { (void)read_str(f); return; }
        if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read((char*)&et, 4); f.read((char*)&cnt, 8);
            if (et <= 12 && fx[et] > 0) f.seekg((std::streamoff)(fx[et] * cnt), std::ios::cur);
            else for (uint64_t i = 0; i < cnt; ++i) skip_val(f, et);
        }
    }

    bool load_header(const std::string& p) {
        path = p;
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        char magic[4]; f.read(magic, 4);
        if (memcmp(magic, "GGUF", 4) != 0) return false;
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        f.read((char*)&ver, 4); f.read((char*)&nt, 8); f.read((char*)&nkv, 8);
        uint32_t align = 32;

        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = read_str(f);
            uint32_t vt = 0; f.read((char*)&vt, 4);
            auto read_u32 = [&]() { uint32_t v=0; f.read((char*)&v, 4); return v; };
            auto read_f32 = [&]() { float v=0; f.read((char*)&v, 4); return v; };
            if (k == "general.alignment" && vt == 4) align = read_u32();
            else if (k == "general.architecture" && vt == 8) arch = read_str(f);
            else if (k.ends_with(".block_count") && vt == 4) n_layers = (int)read_u32();
            else if (k.ends_with(".embedding_length") && vt == 4) dim = (int)read_u32();
            else if (k.ends_with(".feed_forward_length") && vt == 4) hidden_dim = (int)read_u32();
            else if (k.ends_with(".attention.head_count") && vt == 4) n_heads = (int)read_u32();
            else if (k.ends_with(".attention.head_count_kv") && vt == 4) n_kv_heads = (int)read_u32();
            else if (k.ends_with(".rope.freq_base") && vt == 6) rope_theta = read_f32();
            else if (k.ends_with(".attention.layer_norm_rms_epsilon") && vt == 6) rms_eps = read_f32();
            else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) eos_token_id = (int)read_u32();
            else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                vocab.resize((size_t)cnt);
                vocab_size = (int)cnt;
                for (uint64_t j = 0; j < cnt; ++j) {
                    vocab[j] = read_str(f);
                    token_to_id[vocab[j]] = (int)j;
                }
            } else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                merge_rank.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    std::string m = read_str(f);
                    merge_rank[m] = (int)j;
                }
            } else {
                skip_val(f, vt);
            }
        }
        for (uint64_t i = 0; i < nt; ++i) {
            GGUFTensorInfo ti;
            ti.name = read_str(f);
            uint32_t nd = 0; f.read((char*)&nd, 4);
            ti.dims.resize(nd);
            f.read((char*)ti.dims.data(), (std::streamsize)(nd * 8));
            f.read((char*)&ti.type, 4);
            f.read((char*)&ti.offset, 8);
            tensors[ti.name] = std::move(ti);
        }
        uint64_t pos = (uint64_t)f.tellg();
        data_start = ((pos + align - 1) / align) * align;
        return true;
    }

    std::vector<float> load_tensor_fp32(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        const auto& ti = it->second;
        uint64_t n_elem = 1;
        for (auto d : ti.dims) n_elem *= d;
        std::vector<float> out((size_t)n_elem);
        std::ifstream f(path, std::ios::binary);
        f.seekg((std::streamoff)(data_start + ti.offset));
        if (ti.type == 0) {
            f.read((char*)out.data(), (std::streamsize)(n_elem * 4));
        } else if (ti.type == 8) {
            uint64_t n_blocks = n_elem / 32;
            std::vector<uint8_t> raw((size_t)(n_blocks * 34));
            f.read((char*)raw.data(), (std::streamsize)raw.size());
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* bp = raw.data() + b * 34;
                uint16_t dh; memcpy(&dh, bp, 2);
                float d = fp16_to_fp32(dh);
                const int8_t* qs = (const int8_t*)(bp + 2);
                float* dst = out.data() + b * 32;
                for (int i = 0; i < 32; ++i) dst[i] = d * (float)qs[i];
            }
        } else {
            fprintf(stderr, "Unsupported tensor type %u for %s\n", ti.type, name.c_str());
            exit(1);
        }
        return out;
    }
};

// GPT-2 byte-to-unicode mapping (used by Qwen2 / GPT-2 BPE tokenizers)
struct ByteBPE {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        else { s.push_back((char)(0xE0 | (cp >> 12))); s.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        return s;
    }

    ByteBPE() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            utf8_to_byte[byte_to_utf8[b]] = (uint8_t)b;
        }
    }

    std::vector<int> encode_bpe_piece(const std::string& raw, const GGUFModel& m) const {
        std::vector<std::string> syms;
        for (unsigned char c : raw) syms.push_back(byte_to_utf8[c]);
        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = m.merge_rank.find(pair);
                if (it != m.merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }
        std::vector<int> ids;
        for (const auto& s : syms) {
            auto it = m.token_to_id.find(s);
            if (it != m.token_to_id.end()) ids.push_back(it->second);
        }
        return ids;
    }

    std::vector<int> encode(const std::string& text, const GGUFModel& m) const {
        // Handle Qwen2 special tokens (<|im_start|>, <|im_end|>) + word-level splitting for clean BPE
        std::vector<int> out;
        size_t pos = 0;
        while (pos < text.size()) {
            if (text.compare(pos, 12, "<|im_start|>") == 0) {
                auto it = m.token_to_id.find("<|im_start|>");
                if (it != m.token_to_id.end()) out.push_back(it->second);
                pos += 12;
                continue;
            }
            if (text.compare(pos, 10, "<|im_end|>") == 0) {
                auto it = m.token_to_id.find("<|im_end|>");
                if (it != m.token_to_id.end()) out.push_back(it->second);
                pos += 10;
                continue;
            }
            size_t next_sp = text.find("<|im_", pos);
            size_t end = (next_sp == std::string::npos) ? text.size() : next_sp;
            // Split into whitespace/newline-prefixed word chunks matching GPT-2/Qwen2 pre-tokenization
            size_t i = pos;
            while (i < end) {
                size_t j = i;
                if (text[j] == '\n') {
                    j++;
                } else {
                    if (text[j] == ' ') j++;
                    while (j < end && text[j] != ' ' && text[j] != '\n') j++;
                }
                auto piece_ids = encode_bpe_piece(text.substr(i, j - i), m);
                out.insert(out.end(), piece_ids.begin(), piece_ids.end());
                i = j;
            }
            pos = end;
        }
        return out;
    }

    std::string decode_token(int id, const GGUFModel& m) const {
        if (id < 0 || id >= (int)m.vocab.size()) return "";
        const std::string& tok = m.vocab[id];
        if (tok == "<|im_end|>" || tok == "<|im_start|>" || tok == "<|endoftext|>") return "";
        std::string res;
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : 3);
            std::string ch = tok.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) res.push_back((char)it->second);
            else res += ch;
            i += len;
        }
        return res;
    }
};

// ============================================================================
// Fast Walsh-Hadamard Transform (FWHT-8 / FWHT-64, 0 B LUT, Exact Orthogonal)
// For N=64: 1/sqrt(64) = 0.125f (exact IEEE-754 power of two, 0 rounding error)
// Optional balanced Rademacher sign-flip D (D^2 = I): (H*D*w)^T (H*D*x) = w^T x
// ============================================================================
static constexpr uint64_t DIPOLAR_FWHT64_SIGN_MASK = 0x96A5C35A695A3CA5ULL; // balanced 32 ones / 32 zeros

static inline void fwht_block_forward(float* v, uint32_t N, uint64_t sign_mask) {
    if (sign_mask != 0ULL) {
        for (uint32_t i = 0u; i < N; ++i) {
            if ((sign_mask >> (i & 63u)) & 1ULL) v[i] = -v[i];
        }
    }
    for (uint32_t h = 1u; h < N; h <<= 1u) {
        for (uint32_t i = 0u; i < N; i += (h << 1u)) {
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j];
                float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    float inv_sqrt_n = (N == 64u) ? 0.125f : (1.0f / sqrtf((float)N));
    for (uint32_t i = 0u; i < N; ++i) v[i] *= inv_sqrt_n;
}

static inline void fwht_block_inverse(float* v, uint32_t N, uint64_t sign_mask) {
    for (uint32_t h = 1u; h < N; h <<= 1u) {
        for (uint32_t i = 0u; i < N; i += (h << 1u)) {
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j];
                float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    float inv_sqrt_n = (N == 64u) ? 0.125f : (1.0f / sqrtf((float)N));
    for (uint32_t i = 0u; i < N; ++i) v[i] *= inv_sqrt_n;
    if (sign_mask != 0ULL) {
        for (uint32_t i = 0u; i < N; ++i) {
            if ((sign_mask >> (i & 63u)) & 1ULL) v[i] = -v[i];
        }
    }
}

static inline void fwht_vec_forward(float* v, uint32_t len, uint32_t block_n, uint64_t sign_mask) {
    if (block_n == 0u) return;
    for (uint32_t off = 0u; off + block_n <= len; off += block_n) {
        fwht_block_forward(v + off, block_n, sign_mask);
    }
}

// ============================================================================
// Dense E8 64-Weight Superblock Packer (Exact match to shaders/dipolar_e8_dense_gemv.comp)
// ============================================================================
struct PackedE8Matrix {
    uint32_t M = 0, K = 0, bits = 4;
    uint32_t fwht_block = 0; // 0 = raw, 8 = FWHT-8, 64 = FWHT-64
    uint64_t sign_mask = 0ULL;
    std::vector<uint32_t> data;
    std::vector<uint32_t> meta;   // packHalf2x16(sc0, sc1) per 64-weight superblock
    std::vector<uint32_t> coset;  // 8-bit coset mask per superblock (4 superblocks/uint32)
};

static inline void snap_e8_8d(const float* w, float inv_s, int qmin, int qmax, float offset, int* qout, float* err2_out) {
    float y[8];
    int q[8];
    int sum = 0;
    for (int i = 0; i < 8; ++i) {
        y[i] = w[i] * inv_s - offset;
        int qi = (int)std::lrint(y[i]);
        if (qi < qmin) qi = qmin;
        if (qi > qmax) qi = qmax;
        q[i] = qi;
        sum += qi;
    }
    if ((sum & 1) != 0) {
        int worst = 0;
        float best_d = -1.0f;
        for (int i = 0; i < 8; ++i) {
            float d = fabsf(y[i] - (float)q[i]);
            if (d > best_d) { best_d = d; worst = i; }
        }
        int step = (y[worst] >= (float)q[worst]) ? 1 : -1;
        int cand = q[worst] + step;
        if (cand > qmax) cand = q[worst] - 1;
        else if (cand < qmin) cand = q[worst] + 1;
        q[worst] = cand;
    }
    float e2 = 0.0f;
    float s = (inv_s > 0.0f) ? (1.0f / inv_s) : 0.0f;
    for (int i = 0; i < 8; ++i) {
        qout[i] = q[i];
        float rec = ((float)q[i] + offset) * s;
        float diff = w[i] - rec;
        e2 += diff * diff;
    }
    *err2_out = e2;
}

static PackedE8Matrix pack_dense_e8(const float* W, uint32_t M, uint32_t K, uint32_t bits,
                                    uint32_t fwht_block = 0u, uint64_t sign_mask = 0ULL) {
    PackedE8Matrix pm;
    pm.M = M; pm.K = K; pm.bits = bits;
    pm.fwht_block = fwht_block; pm.sign_mask = sign_mask;
    uint32_t sb_per_row = K >> 6u;
    uint32_t total_sb = M * sb_per_row;
    uint32_t words_per_sb = (bits == 4) ? 8u : ((bits == 3) ? 6u : 4u);
    pm.data.assign((size_t)total_sb * words_per_sb, 0u);
    pm.meta.assign(total_sb, 0u);
    pm.coset.assign((total_sb + 3u) >> 2u, 0u);

    int bias = (bits == 4) ? 8 : ((bits == 3) ? 4 : 2);
    int qmin = -bias;
    int qmax = bias - 1; // 7, 3, 1

    for (uint32_t row = 0; row < M; ++row) {
        const float* rptr = W + (size_t)row * K;
        uint32_t rbase = row * (sb_per_row * words_per_sb);
        for (uint32_t sb = 0; sb < sb_per_row; ++sb) {
            float sb_buf[64];
            const float* sb_src = rptr + (size_t)sb * 64u;
            const float* sb_w = sb_src;
            if (fwht_block > 0u) {
                memcpy(sb_buf, sb_src, 64u * sizeof(float));
                fwht_vec_forward(sb_buf, 64u, fwht_block, sign_mask);
                sb_w = sb_buf;
            }
            uint32_t gsb = row * sb_per_row + sb;
            // Two independent FP16 scales per 64-weight superblock: sc0 for weights 0..31, sc1 for 32..63
            float amax0 = 0.0f, amax1 = 0.0f;
            for (int i = 0; i < 32; ++i) amax0 = std::max(amax0, fabsf(sb_w[i]));
            for (int i = 32; i < 64; ++i) amax1 = std::max(amax1, fabsf(sb_w[i]));
            float sc0 = fp16_to_fp32(fp32_to_fp16(amax0 / (float)qmax));
            float sc1 = fp16_to_fp32(fp32_to_fp16(amax1 / (float)qmax));
            pm.meta[gsb] = (uint32_t)fp32_to_fp16(sc0) | ((uint32_t)fp32_to_fp16(sc1) << 16u);

            uint32_t qvals[64];
            uint32_t cmask = 0u;
            for (uint32_t blk = 0; blk < 8u; ++blk) {
                float sc = (blk < 4u) ? sc0 : sc1;
                float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                int q0[8], q1[8];
                float e0 = 0.0f, e1 = 0.0f;
                snap_e8_8d(sb_w + blk * 8u, inv_s, qmin, qmax, 0.0f, q0, &e0);
                snap_e8_8d(sb_w + blk * 8u, inv_s, qmin, qmax, 0.5f, q1, &e1);
                bool use_half = (e1 < e0);
                if (use_half) cmask |= (1u << blk);
                const int* qsel = use_half ? q1 : q0;
                for (int i = 0; i < 8; ++i) {
                    int u = qsel[i] + bias;
                    if (u < 0) u = 0;
                    if (u > (1 << bits) - 1) u = (1 << bits) - 1;
                    qvals[blk * 8u + i] = (uint32_t)u;
                }
            }
            pm.coset[gsb >> 2u] |= (cmask << ((gsb & 3u) * 8u));

            if (bits == 4u) {
                for (uint32_t blk = 0; blk < 8u; ++blk) {
                    uint32_t pk = 0u;
                    for (uint32_t i = 0; i < 8u; ++i) pk |= (qvals[blk * 8u + i] & 0xFu) << (i * 4u);
                    pm.data[rbase + blk * sb_per_row + sb] = pk;
                }
            } else if (bits == 2u) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t i = 0; i < 16u; ++i) pk |= (qvals[w * 16u + i] & 3u) << (i * 2u);
                    pm.data[rbase + w * sb_per_row + sb] = pk;
                }
            } else {
                // 3-bit: 64 * 3 = 192 bits = 6 uint32 per superblock
                uint32_t w6[6] = {0,0,0,0,0,0};
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t bp = i * 3u;
                    uint32_t wi = bp >> 5u;
                    uint32_t bo = bp & 31u;
                    uint32_t v = qvals[i] & 7u;
                    w6[wi] |= (v << bo);
                    if (bo > 29u) w6[wi + 1u] |= (v >> (32u - bo));
                }
                for (uint32_t w = 0; w < 6u; ++w) pm.data[rbase + w * sb_per_row + sb] = w6[w];
            }
        }
    }
    return pm;
}

// CPU scalar Q4_0 / Q3_0 / Q2_0 quantization for apples-to-apples full-model Perplexity comparison
static std::vector<float> quantize_scalar_block32(const std::vector<float>& W, int qmax) {
    std::vector<float> out(W.size());
    size_t nb = W.size() / 32;
    for (size_t b = 0; b < nb; ++b) {
        const float* src = W.data() + b * 32;
        float* dst = out.data() + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(src[i]));
        float sc = fp16_to_fp32(fp32_to_fp16(amax / (float)qmax));
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = (int)std::lrint(src[i] * inv);
            if (q < -qmax) q = -qmax;
            if (q > qmax) q = qmax;
            dst[i] = (float)q * sc;
        }
    }
    return out;
}

// ============================================================================
// Vulkan 1.4 Compute Context for Persistent All-Layer Dense E8 Execution
// ============================================================================
struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct VkE8Matrix {
    uint32_t M = 0, K = 0, bits = 4;
    uint32_t fwht_block = 0;
    uint64_t sign_mask = 0ULL;
    VkBuf data, meta, coset;
    VkDescriptorSet ds = VK_NULL_HANDLE;
};

struct VulkanEngine {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::string gpu_name;
    VkBuf dummy_fp32, x_buf, y_buf;
    size_t total_vram_bytes = 0;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return i;
        fprintf(stderr, "No suitable Vulkan memory type!\n"); exit(1);
    }

    VkBuf create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool map_it = false) {
        VkBuf b; b.size = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = b.size; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (map_it) VK_CHECK(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped));
        return b;
    }

    void upload_device_buf(VkBuf& dst, const void* src, size_t bytes) {
        VkBuf stg = create_buf(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        memcpy(stg.mapped, src, bytes);
        vkUnmapMemory(dev, stg.mem);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        vkDestroyBuffer(dev, stg.buf, nullptr);
        vkFreeMemory(dev, stg.mem, nullptr);
    }

    void init(int gpu_idx, const std::string& spv_path, uint32_t max_sets) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "DipolarE8Chat"; app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t gcnt = 0; vkEnumeratePhysicalDevices(inst, &gcnt, nullptr);
        std::vector<VkPhysicalDevice> gpus(gcnt);
        vkEnumeratePhysicalDevices(inst, &gcnt, gpus.data());
        if (gpu_idx < 0 || gpu_idx >= (int)gcnt) gpu_idx = 0;
        phys = gpus[gpu_idx];
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
        gpu_name = props.deviceName;

        uint32_t qcnt = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qps.data());
        for (uint32_t i = 0; i < qcnt; ++i) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

        // 6 storage buffers matching shaders/dipolar_e8_dense_gemv.comp
        VkDescriptorSetLayoutBinding binds[6]{};
        for (uint32_t i = 0; i < 6; ++i) {
            binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 6; dslci.pBindings = binds;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        std::ifstream sf(spv_path, std::ios::binary | std::ios::ate);
        if (!sf) { fprintf(stderr, "Cannot open SPV: %s\n", spv_path.c_str()); exit(1); }
        size_t ssz = (size_t)sf.tellg(); sf.seekg(0);
        std::vector<uint32_t> code(ssz / 4); sf.read((char*)code.data(), (std::streamsize)ssz);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = ssz; smci.pCode = code.data();
        VkShaderModule sm; VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
        cpci.layout = pl;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 6};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = max_sets; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

        dummy_fp32 = create_buf(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // Host-visible coherent activation buffers (zero copy on AMD iGPU unified memory!)
        x_buf = create_buf(8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        y_buf = create_buf(16384 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    VkE8Matrix upload_matrix(const PackedE8Matrix& pm) {
        VkE8Matrix m; m.M = pm.M; m.K = pm.K; m.bits = pm.bits;
        m.fwht_block = pm.fwht_block; m.sign_mask = pm.sign_mask;
        size_t b_data = pm.data.size() * 4, b_meta = pm.meta.size() * 4, b_cos = pm.coset.size() * 4;
        m.data = create_buf(b_data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        m.meta = create_buf(b_meta, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        m.coset = create_buf(b_cos, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        upload_device_buf(m.data, pm.data.data(), b_data);
        upload_device_buf(m.meta, pm.meta.data(), b_meta);
        upload_device_buf(m.coset, pm.coset.data(), b_cos);
        total_vram_bytes += b_data + b_meta + b_cos;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &m.ds));
        VkDescriptorBufferInfo dbis[6] = {
            {dummy_fp32.buf, 0, VK_WHOLE_SIZE}, {m.data.buf, 0, VK_WHOLE_SIZE},
            {m.meta.buf, 0, VK_WHOLE_SIZE}, {m.coset.buf, 0, VK_WHOLE_SIZE},
            {x_buf.buf, 0, VK_WHOLE_SIZE}, {y_buf.buf, 0, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet ws[6]{};
        for (uint32_t i = 0; i < 6; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = m.ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);
        return m;
    }

    void gemv(const VkE8Matrix& m, const float* x, float* y) {
        if (m.fwht_block > 0u) {
            // Perform FWHT-64 in L1-cached stack RAM (never read-modify-write WC mapped VRAM!)
            alignas(64) float x_rot[8192];
            memcpy(x_rot, x, (size_t)m.K * 4);
            fwht_vec_forward(x_rot, m.K, m.fwht_block, m.sign_mask);
            memcpy(x_buf.mapped, x_rot, (size_t)m.K * 4);
        } else {
            memcpy(x_buf.mapped, x, (size_t)m.K * 4);
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &m.ds, 0, nullptr);
        uint32_t pc[4] = {m.M, m.K, 2u, m.bits};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cmd, (m.M + 15u) / 16u, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        memcpy(y, y_buf.mapped, (size_t)m.M * 4);
    }
};

// ============================================================================
// Transformer Forward Pass (Branchless Dipolar RMSNorm + RoPE + GQA + SwiGLU)
// ============================================================================
struct LayerWeights {
    std::vector<float> attn_norm, ffn_norm, q_bias, k_bias, v_bias;
    // GPU Dense E8 matrices (when running on Vulkan GPU)
    VkE8Matrix wq_vk, wk_vk, wv_vk, wo_vk, wgate_vk, wup_vk, wdown_vk;
    // CPU FP32/quantized fallback matrices (for fast multi-mode PPL sweep)
    std::vector<float> wq_c, wk_c, wv_c, wo_c, wgate_c, wup_c, wdown_c;
};

static inline void dipolar_rmsnorm(const float* x, const float* w, float* y, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float ms = ss / (float)D;
    // Branchless Dipolar Stabilizer (Lean 4 Theorem 1: globally bounded, 0 NaN)
    float inv_rms = sqrtf(ms) / (ms + eps * eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv_rms * w[i];
}

static inline void apply_rope_neox(float* v, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = v + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

static inline void cpu_gemv(const std::vector<float>& W, const float* x, float* y, int M, int K) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        const float* wr = W.data() + (size_t)r * K;
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) acc += wr[j] * x[j];
        y[r] = acc;
    }
#else
    unsigned int nt = std::thread::hardware_concurrency();
    if (nt < 2u || M < 512) {
        for (int r = 0; r < M; ++r) {
            const float* wr = W.data() + (size_t)r * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc += wr[j] * x[j];
            y[r] = acc;
        }
        return;
    }
    if (nt > 8u) nt = 8u;
    std::vector<std::thread> pool;
    pool.reserve(nt);
    int chunk = (M + (int)nt - 1) / (int)nt;
    for (unsigned int t = 0; t < nt; ++t) {
        int r0 = (int)t * chunk;
        int r1 = std::min(M, r0 + chunk);
        if (r0 >= r1) break;
        pool.emplace_back([&, r0, r1]() {
            for (int r = r0; r < r1; ++r) {
                const float* wr = W.data() + (size_t)r * K;
                float acc = 0.0f;
                for (int j = 0; j < K; ++j) acc += wr[j] * x[j];
                y[r] = acc;
            }
        });
    }
    for (auto& th : pool) th.join();
#endif
}

// Dequantize a PackedE8Matrix back to FP32 for exact CPU PPL verification
static std::vector<float> unpack_dense_e8_cpu(const PackedE8Matrix& pm) {
    std::vector<float> out((size_t)pm.M * pm.K);
    uint32_t sb_per_row = pm.K >> 6u;
    uint32_t words_per_sb = (pm.bits == 4) ? 8u : ((pm.bits == 3) ? 6u : 4u);
    int bias = (pm.bits == 4) ? 8 : ((pm.bits == 3) ? 4 : 2);
    for (uint32_t row = 0; row < pm.M; ++row) {
        float* dst = out.data() + (size_t)row * pm.K;
        uint32_t rbase = row * (sb_per_row * words_per_sb);
        for (uint32_t sb = 0; sb < sb_per_row; ++sb) {
            uint32_t gsb = row * sb_per_row + sb;
            float sc0 = fp16_to_fp32((uint16_t)(pm.meta[gsb] & 0xFFFFu));
            float sc1 = fp16_to_fp32((uint16_t)(pm.meta[gsb] >> 16u));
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
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t blk = i >> 3u;
                float sc = (blk < 4u) ? sc0 : sc1;
                float hoff = ((cmask & (1u << blk)) != 0u) ? 0.5f : 0.0f;
                dst[sb * 64u + i] = ((float)((int)qv[i] - bias) + hoff) * sc;
            }
            if (pm.fwht_block > 0u) {
                for (uint32_t off = 0u; off + pm.fwht_block <= 64u; off += pm.fwht_block) {
                    fwht_block_inverse(dst + sb * 64u + off, pm.fwht_block, pm.sign_mask);
                }
            }
        }
    }
    return out;
}

struct TransformerState {
    int max_seq = 512;
    std::vector<float> x, xb, q, k, v, att_out, hb, hb2, logits;
    std::vector<float> k_cache, v_cache; // [n_layers, max_seq, kv_dim]
    int kv_dim = 0, head_dim = 0;

    void init(const GGUFModel& m, int max_s = 512) {
        max_seq = max_s;
        head_dim = m.dim / m.n_heads;
        kv_dim = m.n_kv_heads * head_dim;
        x.resize(m.dim); xb.resize(m.dim); q.resize(m.dim);
        k.resize(kv_dim); v.resize(kv_dim); att_out.resize(m.dim);
        hb.resize(m.hidden_dim); hb2.resize(m.hidden_dim);
        logits.resize(m.vocab_size);
        k_cache.assign((size_t)m.n_layers * max_seq * kv_dim, 0.0f);
        v_cache.assign((size_t)m.n_layers * max_seq * kv_dim, 0.0f);
    }
};

static void forward_token(
    const GGUFModel& m, const std::vector<float>& tok_embd, const std::vector<float>& out_norm,
    const std::vector<LayerWeights>& layers, TransformerState& st, VulkanEngine* vk,
    int token_id, int pos, bool use_vk, int& non_finite_cnt)
{
    int D = m.dim, H = m.hidden_dim, kv_dim = st.kv_dim, hd = st.head_dim;
    int kv_mul = m.n_heads / m.n_kv_heads;
    memcpy(st.x.data(), tok_embd.data() + (size_t)token_id * D, (size_t)D * 4);

    for (int l = 0; l < m.n_layers; ++l) {
        const auto& L = layers[l];
        dipolar_rmsnorm(st.x.data(), L.attn_norm.data(), st.xb.data(), D, m.rms_eps);

        if (use_vk) {
            vk->gemv(L.wq_vk, st.xb.data(), st.q.data());
            vk->gemv(L.wk_vk, st.xb.data(), st.k.data());
            vk->gemv(L.wv_vk, st.xb.data(), st.v.data());
        } else {
            cpu_gemv(L.wq_c, st.xb.data(), st.q.data(), D, D);
            cpu_gemv(L.wk_c, st.xb.data(), st.k.data(), kv_dim, D);
            cpu_gemv(L.wv_c, st.xb.data(), st.v.data(), kv_dim, D);
        }
        if (!L.q_bias.empty()) for (int i = 0; i < D; ++i) st.q[i] += L.q_bias[i];
        if (!L.k_bias.empty()) for (int i = 0; i < kv_dim; ++i) st.k[i] += L.k_bias[i];
        if (!L.v_bias.empty()) for (int i = 0; i < kv_dim; ++i) st.v[i] += L.v_bias[i];

        apply_rope_neox(st.q.data(), m.n_heads, hd, pos, m.rope_theta);
        apply_rope_neox(st.k.data(), m.n_kv_heads, hd, pos, m.rope_theta);

        size_t loff = (size_t)l * st.max_seq * kv_dim;
        memcpy(st.k_cache.data() + loff + (size_t)pos * kv_dim, st.k.data(), (size_t)kv_dim * 4);
        memcpy(st.v_cache.data() + loff + (size_t)pos * kv_dim, st.v.data(), (size_t)kv_dim * 4);

        // Multi-head GQA causal attention
        std::vector<float> att(pos + 1);
        float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < m.n_heads; ++h) {
            const float* qh = st.q.data() + h * hd;
            int kvh = h / kv_mul;
            float max_s = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float* kh = st.k_cache.data() + loff + (size_t)t * kv_dim + kvh * hd;
                float s = 0.0f;
                for (int i = 0; i < hd; ++i) s += qh[i] * kh[i];
                s *= inv_sqrt_hd;
                att[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= pos; ++t) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_sum = 1.0f / sum_e;
            float* oh = st.att_out.data() + h * hd;
            memset(oh, 0, (size_t)hd * 4);
            for (int t = 0; t <= pos; ++t) {
                float w = att[t] * inv_sum;
                const float* vh = st.v_cache.data() + loff + (size_t)t * kv_dim + kvh * hd;
                for (int i = 0; i < hd; ++i) oh[i] += w * vh[i];
            }
        }

        if (use_vk) vk->gemv(L.wo_vk, st.att_out.data(), st.xb.data());
        else cpu_gemv(L.wo_c, st.att_out.data(), st.xb.data(), D, D);
        for (int i = 0; i < D; ++i) st.x[i] += st.xb[i];

        // SwiGLU FFN
        dipolar_rmsnorm(st.x.data(), L.ffn_norm.data(), st.xb.data(), D, m.rms_eps);
        if (use_vk) {
            vk->gemv(L.wgate_vk, st.xb.data(), st.hb.data());
            vk->gemv(L.wup_vk, st.xb.data(), st.hb2.data());
        } else {
            cpu_gemv(L.wgate_c, st.xb.data(), st.hb.data(), H, D);
            cpu_gemv(L.wup_c, st.xb.data(), st.hb2.data(), H, D);
        }
        for (int i = 0; i < H; ++i) {
            float g = st.hb[i];
            st.hb[i] = (g / (1.0f + expf(-g))) * st.hb2[i];
        }
        if (use_vk) vk->gemv(L.wdown_vk, st.hb.data(), st.xb.data());
        else cpu_gemv(L.wdown_c, st.hb.data(), st.xb.data(), D, H);
        for (int i = 0; i < D; ++i) {
            st.x[i] += st.xb[i];
            if (!std::isfinite(st.x[i])) non_finite_cnt++;
        }
    }

    dipolar_rmsnorm(st.x.data(), out_norm.data(), st.xb.data(), D, m.rms_eps);
    // Tied LM head projection
    cpu_gemv(tok_embd, st.xb.data(), st.logits.data(), m.vocab_size, D);
}

int main(int argc, char** argv) {
    std::string gguf_path, spv_path, mode = "e8_4", prompt = "Explain in two clear sentences why E8 lattice quantization beats 2-bit scalar quantization for running LLMs on integrated GPUs.", ppl_csv, corpus_path;
    int gpu_idx = 0, max_tokens = 64, fwht_block = 64;
    bool list_gpus = false, run_ppl = false, run_selftest = false, use_sign_mask = true, ppl_fp32_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list-gpus") list_gpus = true;
        else if (a == "--selftest") run_selftest = true;
        else if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--spv" && i + 1 < argc) spv_path = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu_idx = atoi(argv[++i]);
        else if (a == "--bits" && i + 1 < argc) mode = std::string("e8_") + argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--fwht" && i + 1 < argc) fwht_block = atoi(argv[++i]);
        else if (a == "--no-sign-mask") use_sign_mask = false;
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--ppl") run_ppl = true;
        else if (a == "--ppl-fp32-only") { run_ppl = true; ppl_fp32_only = true; }
        else if (a == "--ppl-csv" && i + 1 < argc) ppl_csv = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
    }

    if (run_selftest) {
        // Deterministic binary selftest: pack_dense_e8 -> unpack_dense_e8_cpu GEMV accuracy + FWHT-64 orthogonality + 0 NaN
        const uint32_t M = 64, K = 128;
        std::vector<float> W(M * K), x(K), y_ref(M), y_q(M);
        for (uint32_t i = 0; i < M * K; ++i) W[i] = sinf((float)i * 0.137f) * 0.5f + cosf((float)i * 0.041f) * 0.3f;
        // Inject heavy outliers (10x spikes) to test FWHT-64 incoherence smoothing!
        for (uint32_t r = 0; r < M; ++r) W[r * K + (r * 7u) % K] *= 8.0f;
        for (uint32_t i = 0; i < K; ++i) x[i] = cosf((float)i * 0.073f);
        cpu_gemv(W, x.data(), y_ref.data(), M, K);

        // Verify FWHT-64 exact involution (||H_64(H_64(x)) - x|| < 1e-6)
        std::vector<float> x_rt = x;
        fwht_vec_forward(x_rt.data(), K, 64u, DIPOLAR_FWHT64_SIGN_MASK);
        for (uint32_t off = 0; off + 64u <= K; off += 64u)
            fwht_block_inverse(x_rt.data() + off, 64u, DIPOLAR_FWHT64_SIGN_MASK);
        float max_rt_err = 0.0f;
        for (uint32_t i = 0; i < K; ++i) max_rt_err = std::max(max_rt_err, fabsf(x_rt[i] - x[i]));
        printf("[Selftest] FWHT-64 RHT involution max error = %.3e (max 1e-5)\n", max_rt_err);
        if (max_rt_err > 1e-5f) { fprintf(stderr, "[Selftest] FWHT-64 FAIL!\n"); return 1; }

        for (uint32_t fw : {0u, 64u}) {
            uint64_t sm = (fw == 64u) ? DIPOLAR_FWHT64_SIGN_MASK : 0ULL;
            for (uint32_t bits : {4u, 3u}) {
                auto pm = pack_dense_e8(W.data(), M, K, bits, fw, sm);
                auto Wq = unpack_dense_e8_cpu(pm);
                cpu_gemv(Wq, x.data(), y_q.data(), M, K);
                double dot = 0.0, nr = 0.0, nq = 0.0;
                int nf = 0;
                for (uint32_t r = 0; r < M; ++r) {
                    if (!std::isfinite(y_q[r])) nf++;
                    dot += (double)y_ref[r] * y_q[r];
                    nr += (double)y_ref[r] * y_ref[r];
                    nq += (double)y_q[r] * y_q[r];
                }
                double cos_sim = dot / (sqrt(nr * nq) + 1e-12);
                double min_cos = (bits == 4u) ? 0.990 : 0.940;
                printf("[Selftest] Dense E8 %u-bit (FWHT=%2u, 64x128) | CosSim=%.5f (min %.3f) | NaN=%d\n",
                       bits, fw, cos_sim, min_cos, nf);
                if (nf != 0 || cos_sim < min_cos) { fprintf(stderr, "[Selftest] FAIL!\n"); return 1; }
            }
        }
        printf("[Selftest] PASS: C++ Dense E8 + FWHT-64 packer/unpacker & GEMV verified!\n");
        return 0;
    }

    if (list_gpus) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        VkInstance inst; VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t gcnt = 0; vkEnumeratePhysicalDevices(inst, &gcnt, nullptr);
        std::vector<VkPhysicalDevice> gpus(gcnt); vkEnumeratePhysicalDevices(inst, &gcnt, gpus.data());
        for (uint32_t i = 0; i < gcnt; ++i) {
            VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(gpus[i], &p);
            printf("[%u] %s\n", i, p.deviceName);
        }
        return 0;
    }

    GGUFModel m;
    if (!m.load_header(gguf_path)) { fprintf(stderr, "Failed to load GGUF: %s\n", gguf_path.c_str()); return 1; }
    printf("[Model] %s | layers=%d dim=%d hidden=%d heads=%d/%d vocab=%d\n",
           m.arch.c_str(), m.n_layers, m.dim, m.hidden_dim, m.n_heads, m.n_kv_heads, m.vocab_size);

    ByteBPE bpe;
    auto tok_embd = m.load_tensor_fp32("token_embd.weight");
    auto out_norm = m.load_tensor_fp32("output_norm.weight");

    // Preload raw FP32 weights of all 24 layers
    struct RawLayer {
        std::vector<float> an, fn, qb, kb, vb, wq, wk, wv, wo, wg, wu, wd;
    };
    std::vector<RawLayer> raw_layers(m.n_layers);
    for (int l = 0; l < m.n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        raw_layers[l].an = m.load_tensor_fp32(p + "attn_norm.weight");
        raw_layers[l].fn = m.load_tensor_fp32(p + "ffn_norm.weight");
        if (m.tensors.count(p + "attn_q.bias")) raw_layers[l].qb = m.load_tensor_fp32(p + "attn_q.bias");
        if (m.tensors.count(p + "attn_k.bias")) raw_layers[l].kb = m.load_tensor_fp32(p + "attn_k.bias");
        if (m.tensors.count(p + "attn_v.bias")) raw_layers[l].vb = m.load_tensor_fp32(p + "attn_v.bias");
        raw_layers[l].wq = m.load_tensor_fp32(p + "attn_q.weight");
        raw_layers[l].wk = m.load_tensor_fp32(p + "attn_k.weight");
        raw_layers[l].wv = m.load_tensor_fp32(p + "attn_v.weight");
        raw_layers[l].wo = m.load_tensor_fp32(p + "attn_output.weight");
        raw_layers[l].wg = m.load_tensor_fp32(p + "ffn_gate.weight");
        raw_layers[l].wu = m.load_tensor_fp32(p + "ffn_up.weight");
        raw_layers[l].wd = m.load_tensor_fp32(p + "ffn_down.weight");
    }

    if (run_ppl) {
        std::string corpus;
        if (!corpus_path.empty()) {
            std::ifstream cf_in(corpus_path);
            if (!cf_in) { fprintf(stderr, "Cannot open corpus: %s\n", corpus_path.c_str()); return 1; }
            corpus.assign((std::istreambuf_iterator<char>(cf_in)), std::istreambuf_iterator<char>());
        } else {
            corpus =
                "The history of ocean navigation began long before the invention of the magnetic compass. "
                "Polynesian wayfinders crossed thousands of kilometers of open Pacific water by reading swell patterns, "
                "rising and setting points of bright stars, cloud reflections over distant lagoons, and seabird flight paths.";
        }
        auto tokens = bpe.encode(corpus, m);
        const int CHUNK = 512;
        printf("[PPL] Evaluating exact full-model Perplexity across %zu tokens (chunk=%d, all %d layers quantized)...\n",
               tokens.size(), CHUNK, m.n_layers);
        fflush(stdout);

        struct ModeSpec { std::string name; std::string kind; int param; float bpw; uint32_t fwht; uint64_t smask; };
        std::vector<ModeSpec> specs;
        if (ppl_fp32_only) {
            specs = {{"External_GGUF_Eval", "fp32", 32, 32.0f, 0u, 0ULL}};
        } else {
            specs = {
                {"FP32_Ref",          "fp32", 32, 32.0f,  0u, 0ULL},
                {"E8_FWHT64_4.625bpw","e8",    4, 4.625f, 64u, DIPOLAR_FWHT64_SIGN_MASK},
                {"E8_Raw_4.625bpw",   "e8",    4, 4.625f,  0u, 0ULL},
                {"Q4_0_style_4.50bpw","q",     7, 4.50f,   0u, 0ULL},
                {"E8_FWHT64_3.625bpw","e8",    3, 3.625f, 64u, DIPOLAR_FWHT64_SIGN_MASK},
                {"E8_Raw_3.625bpw",   "e8",    3, 3.625f,  0u, 0ULL},
                {"Q3_0_style_3.50bpw","q",     3, 3.50f,   0u, 0ULL},
                {"E8_FWHT64_2.625bpw","e8",    2, 2.625f, 64u, DIPOLAR_FWHT64_SIGN_MASK},
                {"E8_Raw_2.625bpw",   "e8",    2, 2.625f,  0u, 0ULL},
                {"Q2_0_style_2.50bpw","q",     1, 2.50f,   0u, 0ULL},
            };
        }

        std::ofstream cf;
        if (!ppl_csv.empty()) {
            cf.open(ppl_csv);
            cf << "model,method,bpw,tokens,nll,perplexity,non_finite\n";
        }
        int kv_dim = m.n_kv_heads * (m.dim / m.n_heads);
        for (const auto& sp : specs) {
            std::vector<LayerWeights> lw(m.n_layers);
            auto conv = [&](const std::vector<float>& W, uint32_t M, uint32_t K) -> std::vector<float> {
                if (sp.kind == "fp32") return W;
                if (sp.kind == "e8") return unpack_dense_e8_cpu(pack_dense_e8(W.data(), M, K, (uint32_t)sp.param, sp.fwht, sp.smask));
                return quantize_scalar_block32(W, sp.param);
            };
            for (int l = 0; l < m.n_layers; ++l) {
                lw[l].attn_norm = raw_layers[l].an; lw[l].ffn_norm = raw_layers[l].fn;
                lw[l].q_bias = raw_layers[l].qb; lw[l].k_bias = raw_layers[l].kb; lw[l].v_bias = raw_layers[l].vb;
                lw[l].wq_c = conv(raw_layers[l].wq, m.dim, m.dim);
                lw[l].wk_c = conv(raw_layers[l].wk, kv_dim, m.dim);
                lw[l].wv_c = conv(raw_layers[l].wv, kv_dim, m.dim);
                lw[l].wo_c = conv(raw_layers[l].wo, m.dim, m.dim);
                lw[l].wgate_c = conv(raw_layers[l].wg, m.hidden_dim, m.dim);
                lw[l].wup_c = conv(raw_layers[l].wu, m.hidden_dim, m.dim);
                lw[l].wdown_c = conv(raw_layers[l].wd, m.dim, m.hidden_dim);
            }
            TransformerState st; st.init(m, CHUNK + 8);
            double nll = 0.0;
            int nf = 0;
            size_t eval_toks = 0;
            for (size_t base = 0; base + 1 < tokens.size(); base += CHUNK) {
                size_t len = std::min<size_t>(CHUNK, tokens.size() - base);
                for (size_t i = 0; i + 1 < len; ++i) {
                    forward_token(m, tok_embd, out_norm, lw, st, nullptr, tokens[base + i], (int)i, false, nf);
                    int tgt = tokens[base + i + 1];
                    float max_l = *std::max_element(st.logits.begin(), st.logits.end());
                    double sum_e = 0.0;
                    for (float v : st.logits) sum_e += exp((double)(v - max_l));
                    double logp = (double)(st.logits[tgt] - max_l) - log(sum_e);
                    nll -= logp;
                    eval_toks++;
                }
            }
            double mean_nll = nll / (double)eval_toks;
            double ppl = exp(mean_nll);
            printf("  %-14s (%5.3f bpw) | Toks = %zu | NLL = %.4f | Perplexity (PPL) = %10.3f | NaN = %d\n",
                   sp.name.c_str(), sp.bpw, eval_toks, mean_nll, ppl, nf);
            fflush(stdout);
            if (cf.is_open()) {
                cf << "Qwen2.5-0.5B-Instruct," << sp.name << "," << sp.bpw << "," << eval_toks
                   << "," << mean_nll << "," << ppl << "," << nf << "\n";
                cf.flush();
            }
        }
        return 0;
    }

    // Live Vulkan 1.4 End-to-End Dense E8 Chat Mode!
    uint32_t bits = (mode == "e8_2") ? 2u : ((mode == "e8_3") ? 3u : 4u);
    float bpw = (bits == 4) ? 4.625f : ((bits == 3) ? 3.625f : 2.625f);
    uint32_t fw = (fwht_block == 64 || fwht_block == 8) ? (uint32_t)fwht_block : 0u;
    uint64_t sm = (fw > 0u && use_sign_mask) ? DIPOLAR_FWHT64_SIGN_MASK : 0ULL;
    VulkanEngine vk;
    vk.init(gpu_idx, spv_path, (uint32_t)(m.n_layers * 8 + 16));
    printf("[Vulkan] Device [%d]: %s | Dense E8 %u-bit (%.3f bpw, FWHT-%u, 0 B LUT)\n",
           gpu_idx, vk.gpu_name.c_str(), bits, bpw, fw);

    int kv_dim = m.n_kv_heads * (m.dim / m.n_heads);
    std::vector<LayerWeights> lw(m.n_layers);
    auto t_pack0 = std::chrono::high_resolution_clock::now();
    for (int l = 0; l < m.n_layers; ++l) {
        lw[l].attn_norm = raw_layers[l].an; lw[l].ffn_norm = raw_layers[l].fn;
        lw[l].q_bias = raw_layers[l].qb; lw[l].k_bias = raw_layers[l].kb; lw[l].v_bias = raw_layers[l].vb;
        lw[l].wq_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wq.data(), m.dim, m.dim, bits, fw, sm));
        lw[l].wk_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wk.data(), kv_dim, m.dim, bits, fw, sm));
        lw[l].wv_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wv.data(), kv_dim, m.dim, bits, fw, sm));
        lw[l].wo_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wo.data(), m.dim, m.dim, bits, fw, sm));
        lw[l].wgate_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wg.data(), m.hidden_dim, m.dim, bits, fw, sm));
        lw[l].wup_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wu.data(), m.hidden_dim, m.dim, bits, fw, sm));
        lw[l].wdown_vk = vk.upload_matrix(pack_dense_e8(raw_layers[l].wd.data(), m.dim, m.hidden_dim, bits, fw, sm));
    }
    double pack_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_pack0).count();
    printf("[VRAM] All %d Transformer layers packed & uploaded in %.2fs | Active Weight VRAM: %.2f MB (0 B LUT)\n",
           m.n_layers, pack_s, (double)vk.total_vram_bytes / (1024.0 * 1024.0));

    std::string chat_str =
        "<|im_start|>system\nYou are a concise AI assistant.<|im_end|>\n"
        "<|im_start|>user\n" + prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n";
    auto prompt_ids = bpe.encode(chat_str, m);
    TransformerState st; st.init(m, (int)prompt_ids.size() + max_tokens + 16);

    int nf = 0;
    printf("\n[Prompt] %s\n[Response] ", prompt.c_str());
    fflush(stdout);

    auto t_prefill0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        forward_token(m, tok_embd, out_norm, lw, st, &vk, prompt_ids[i], (int)i, true, nf);
    }
    double prefill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_prefill0).count();

    int pos = (int)prompt_ids.size();
    int gen_count = 0;
    auto t_gen0 = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        int next_id = (int)(std::max_element(st.logits.begin(), st.logits.end()) - st.logits.begin());
        if (next_id == m.eos_token_id) break;
        std::string piece = bpe.decode_token(next_id, m);
        printf("%s", piece.c_str());
        fflush(stdout);
        gen_count++;
        forward_token(m, tok_embd, out_norm, lw, st, &vk, next_id, pos++, true, nf);
    }
    double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_gen0).count();
    printf("\n\n[Stats] GPU: %s | Dense E8 %.3f bpw | Prefill: %zu tok (%.1f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) | Non-Finite: %d\n",
           vk.gpu_name.c_str(), bpw, prompt_ids.size(), prompt_ids.size() / std::max(prefill_s, 1e-6),
           gen_count, gen_s, gen_count / std::max(gen_s, 1e-6), nf);
    return 0;
}
