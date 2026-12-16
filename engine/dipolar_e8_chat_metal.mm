/*
 * Dipolar E8 LLM v1.2.0 — 100% GPU-Resident 1-CommandBuffer/Token Apple Silicon Metal Engine
 *
 * Zero Vulkan / Zero MoltenVK required! Loads a real Q8_0 / F32 Qwen2 / Llama GGUF model directly
 * from local Ollama blobs on macOS (MacBook Air / Mac Mini / Mac Studio M1–M4), packs all
 * Transformer layers + tied LM-head into Unified-Memory Dense E8 + FWHT-64 superblocks
 * (4.625 / 3.625 / 2.625 bpw, 0 B LUT, 0 NaN), and executes the entire Transformer forward pass
 * (RMSNorm, FWHT-64, Q/K/V, RoPE, KV-Cache, Online GQA Attention, SwiGLU, LM-Head & Argmax) in
 * ONE single MTLCommandBuffer per token via shaders/dipolar_e8_dense_gemv.metal.
 *
 * Build on macOS Apple Silicon:
 *   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
 *       engine/dipolar_e8_chat_metal.mm -o dipolar_e8_chat_metal
 *
 * Run live chat:
 *   ./dipolar_e8_chat_metal --gguf <path> --metal shaders/dipolar_e8_dense_gemv.metal --bits 4 --fwht 64 \
 *       --prompt "Explain how Apple Silicon unified memory runs local LLMs."
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dipolar_e8_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static std::string mtl_to_hex(const std::string& s) {
    static const char* hd = "0123456789abcdef";
    std::string o; o.reserve(s.size() * 2);
    for (unsigned char c : s) { o.push_back(hd[c >> 4]); o.push_back(hd[c & 15]); }
    return o;
}

static std::string mtl_from_hex(const std::string& h) {
    std::string o; o.reserve(h.size() / 2);
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    for (size_t i = 0; i + 1 < h.size(); i += 2) o.push_back((char)((hv(h[i]) << 4) | hv(h[i + 1])));
    return o;
}
#include <string>
#include <unordered_map>
#include <vector>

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
    float out; memcpy(&out, &f, 4); return out;
}

static inline uint16_t fp32_to_fp16(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct GGUFModel {
    std::string path, arch = "qwen2";
    uint64_t data_start = 0;
    int n_layers = 24, dim = 896, hidden_dim = 4864, n_heads = 14, n_kv_heads = 2, vocab_size = 151936, eos_token_id = 151645;
    float rope_theta = 1000000.0f, rms_eps = 1e-6f;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id, merge_rank;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;

    static std::string read_str(std::ifstream& f) {
        uint64_t n = 0; f.read((char*)&n, 8);
        std::string s(n, '\0'); f.read(s.data(), (std::streamsize)n); return s;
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
        path = p; std::ifstream f(p, std::ios::binary); if (!f) return false;
        char magic[4]; f.read(magic, 4); if (memcmp(magic, "GGUF", 4) != 0) return false;
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        f.read((char*)&ver, 4); f.read((char*)&nt, 8); f.read((char*)&nkv, 8);
        uint32_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = read_str(f); uint32_t vt = 0; f.read((char*)&vt, 4);
            auto r32 = [&]() { uint32_t v = 0; f.read((char*)&v, 4); return v; };
            auto rf32 = [&]() { float v = 0; f.read((char*)&v, 4); return v; };
            if (k == "general.alignment" && vt == 4) align = r32();
            else if (k == "general.architecture" && vt == 8) arch = read_str(f);
            else if (k.ends_with(".block_count") && vt == 4) n_layers = (int)r32();
            else if (k.ends_with(".embedding_length") && vt == 4) dim = (int)r32();
            else if (k.ends_with(".feed_forward_length") && vt == 4) hidden_dim = (int)r32();
            else if (k.ends_with(".attention.head_count") && vt == 4) n_heads = (int)r32();
            else if (k.ends_with(".attention.head_count_kv") && vt == 4) n_kv_heads = (int)r32();
            else if (k.ends_with(".rope.freq_base") && vt == 6) rope_theta = rf32();
            else if (k.ends_with(".attention.layer_norm_rms_epsilon") && vt == 6) rms_eps = rf32();
            else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) eos_token_id = (int)r32();
            else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                vocab.resize((size_t)cnt); vocab_size = (int)cnt;
                for (uint64_t j = 0; j < cnt; ++j) { vocab[j] = read_str(f); token_to_id[vocab[j]] = (int)j; }
            } else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                merge_rank.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) merge_rank[read_str(f)] = (int)j;
            } else skip_val(f, vt);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            GGUFTensorInfo ti; ti.name = read_str(f);
            uint32_t nd = 0; f.read((char*)&nd, 4); ti.dims.resize(nd);
            f.read((char*)ti.dims.data(), (std::streamsize)(nd * 8));
            f.read((char*)&ti.type, 4); f.read((char*)&ti.offset, 8);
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
        uint64_t n_elem = 1; for (auto d : ti.dims) n_elem *= d;
        std::vector<float> out((size_t)n_elem);
        std::ifstream f(path, std::ios::binary); f.seekg((std::streamoff)(data_start + ti.offset));
        if (ti.type == 0) {
            f.read((char*)out.data(), (std::streamsize)(n_elem * 4));
        } else if (ti.type == 8) {
            uint64_t n_blocks = n_elem / 32;
            std::vector<uint8_t> raw((size_t)(n_blocks * 34));
            f.read((char*)raw.data(), (std::streamsize)raw.size());
            for (uint64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* bp = raw.data() + b * 34;
                uint16_t dh; memcpy(&dh, bp, 2); float d = fp16_to_fp32(dh);
                const int8_t* qs = (const int8_t*)(bp + 2);
                float* dst = out.data() + b * 32;
                for (int i = 0; i < 32; ++i) dst[i] = d * (float)qs[i];
            }
        } else {
            fprintf(stderr, "Unsupported GGUF tensor type %u for %s (use Q8_0 or F32)\n", ti.type, name.c_str());
            exit(1);
        }
        return out;
    }
};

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
            int best_rank = std::numeric_limits<int>::max(); size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = m.merge_rank.find(syms[i] + " " + syms[i + 1]);
                if (it != m.merge_rank.end() && it->second < best_rank) { best_rank = it->second; best_idx = i; }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }
        std::vector<int> ids;
        for (const auto& s : syms) { auto it = m.token_to_id.find(s); if (it != m.token_to_id.end()) ids.push_back(it->second); }
        return ids;
    }
    std::vector<int> encode(const std::string& text, const GGUFModel& m) const {
        std::vector<int> out; size_t pos = 0;
        while (pos < text.size()) {
            if (text.compare(pos, 12, "<|im_start|>") == 0) {
                auto it = m.token_to_id.find("<|im_start|>"); if (it != m.token_to_id.end()) out.push_back(it->second);
                pos += 12; continue;
            }
            if (text.compare(pos, 10, "<|im_end|>") == 0) {
                auto it = m.token_to_id.find("<|im_end|>"); if (it != m.token_to_id.end()) out.push_back(it->second);
                pos += 10; continue;
            }
            size_t next_sp = text.find("<|im_", pos);
            size_t end = (next_sp == std::string::npos) ? text.size() : next_sp;
            size_t i = pos;
            while (i < end) {
                size_t j = i;
                if (text[j] == '\n') j++;
                else { if (text[j] == ' ') j++; while (j < end && text[j] != ' ' && text[j] != '\n') j++; }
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
        std::string res; size_t i = 0;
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

// Exact FWHT-64 / FWHT-8 (identical to dipolar_e8_chat_vulkan.cpp & Lean 4 Theorems 31–34)
static constexpr uint64_t DIPOLAR_FWHT64_SIGN_MASK = 0x96A5C35A695A3CA5ULL;

static inline void fwht_block_forward(float* v, uint32_t N, uint64_t sign_mask) {
    if (sign_mask != 0ULL)
        for (uint32_t i = 0u; i < N; ++i)
            if ((sign_mask >> (i & 63u)) & 1ULL) v[i] = -v[i];
    for (uint32_t h = 1u; h < N; h <<= 1u)
        for (uint32_t i = 0u; i < N; i += (h << 1u))
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b; v[j + h] = a - b;
            }
    float inv_sqrt_n = (N == 64u) ? 0.125f : (1.0f / sqrtf((float)N));
    for (uint32_t i = 0u; i < N; ++i) v[i] *= inv_sqrt_n;
}

static inline void fwht_vec_forward(float* v, uint32_t len, uint32_t block_n, uint64_t sign_mask) {
    if (block_n == 0u) return;
    for (uint32_t off = 0u; off + block_n <= len; off += block_n) fwht_block_forward(v + off, block_n, sign_mask);
}

struct PackedE8Matrix {
    uint32_t M = 0, K = 0, bits = 4, fwht_block = 64;
    uint64_t sign_mask = DIPOLAR_FWHT64_SIGN_MASK;
    std::vector<uint32_t> data, meta, coset;
};

static inline void snap_e8_8d(const float* w, float inv_s, int qmin, int qmax, float offset, int* qout, float* err2_out) {
    float y[8]; int q[8]; int sum = 0;
    for (int i = 0; i < 8; ++i) {
        y[i] = w[i] * inv_s - offset;
        int qi = (int)std::lrint(y[i]);
        qi = std::clamp(qi, qmin, qmax);
        q[i] = qi; sum += qi;
    }
    if ((sum & 1) != 0) {
        int worst = 0; float best_d = -1.0f;
        for (int i = 0; i < 8; ++i) { float d = fabsf(y[i] - (float)q[i]); if (d > best_d) { best_d = d; worst = i; } }
        int step = (y[worst] >= (float)q[worst]) ? 1 : -1;
        int cand = q[worst] + step;
        if (cand > qmax) cand = q[worst] - 1; else if (cand < qmin) cand = q[worst] + 1;
        q[worst] = cand;
    }
    float e2 = 0.0f, s = (inv_s > 0.0f) ? (1.0f / inv_s) : 0.0f;
    for (int i = 0; i < 8; ++i) { qout[i] = q[i]; float d = w[i] - ((float)q[i] + offset) * s; e2 += d * d; }
    *err2_out = e2;
}

static PackedE8Matrix pack_dense_e8(const float* W, uint32_t M, uint32_t K, uint32_t bits, uint32_t fwht_block, uint64_t sign_mask) {
    PackedE8Matrix pm; pm.M = M; pm.K = K; pm.bits = bits; pm.fwht_block = fwht_block; pm.sign_mask = sign_mask;
    uint32_t sb_per_row = K >> 6u, total_sb = M * sb_per_row;
    uint32_t words_per_sb = (bits == 4) ? 8u : ((bits == 3) ? 6u : 4u);
    pm.data.assign((size_t)total_sb * words_per_sb, 0u);
    pm.meta.assign(total_sb, 0u);
    pm.coset.assign((total_sb + 3u) >> 2u, 0u);
    int bias = (bits == 4) ? 8 : ((bits == 3) ? 4 : 2), qmin = -bias, qmax = bias - 1;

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
            float amax0 = 0.0f, amax1 = 0.0f;
            for (int i = 0; i < 32; ++i) amax0 = std::max(amax0, fabsf(sb_w[i]));
            for (int i = 32; i < 64; ++i) amax1 = std::max(amax1, fabsf(sb_w[i]));
            float sc0 = fp16_to_fp32(fp32_to_fp16(amax0 / (float)qmax));
            float sc1 = fp16_to_fp32(fp32_to_fp16(amax1 / (float)qmax));
            pm.meta[gsb] = (uint32_t)fp32_to_fp16(sc0) | ((uint32_t)fp32_to_fp16(sc1) << 16u);
            uint32_t qvals[64], cmask = 0u;
            for (uint32_t blk = 0; blk < 8u; ++blk) {
                float sc = (blk < 4u) ? sc0 : sc1, inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                int q0[8], q1[8]; float e0 = 0.0f, e1 = 0.0f;
                snap_e8_8d(sb_w + blk * 8u, inv_s, qmin, qmax, 0.0f, q0, &e0);
                snap_e8_8d(sb_w + blk * 8u, inv_s, qmin, qmax, 0.5f, q1, &e1);
                bool use_half = (e1 < e0); if (use_half) cmask |= (1u << blk);
                const int* qsel = use_half ? q1 : q0;
                for (int i = 0; i < 8; ++i) qvals[blk * 8u + i] = (uint32_t)std::clamp(qsel[i] + bias, 0, (1 << bits) - 1);
            }
            pm.coset[gsb >> 2u] |= (cmask << ((gsb & 3u) * 8u));
            if (bits == 4u) {
                for (uint32_t blk = 0; blk < 8u; ++blk) {
                    uint32_t pk = 0u; for (uint32_t i = 0; i < 8u; ++i) pk |= (qvals[blk * 8u + i] & 0xFu) << (i * 4u);
                    pm.data[rbase + blk * sb_per_row + sb] = pk;
                }
            } else if (bits == 2u) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t pk = 0u; for (uint32_t i = 0; i < 16u; ++i) pk |= (qvals[w * 16u + i] & 3u) << (i * 2u);
                    pm.data[rbase + w * sb_per_row + sb] = pk;
                }
            } else {
                uint32_t w6[6] = {0,0,0,0,0,0};
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t bp = i * 3u, wi = bp >> 5u, bo = bp & 31u, v = qvals[i] & 7u;
                    w6[wi] |= (v << bo); if (bo > 29u) w6[wi + 1u] |= (v >> (32u - bo));
                }
                for (uint32_t w = 0; w < 6u; ++w) pm.data[rbase + w * sb_per_row + sb] = w6[w];
            }
        }
    }
    return pm;
}

struct DenseE8Params { uint32_t M, K, bits; float eps; };

struct MetalOpsPush {
    uint32_t op, p0, p1, p2, p3;
    float    f0;
    uint32_t sign_lo, sign_hi;
};

struct MetalE8Matrix {
    uint32_t M = 0, K = 0, bits = 4, fwht_block = 64;
    uint64_t sign_mask = DIPOLAR_FWHT64_SIGN_MASK;
    id<MTLBuffer> data = nil, meta = nil, coset = nil;
};

struct MetalEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_gemv = nil;
    id<MTLComputePipelineState> pso_ops  = nil;
    id<MTLBuffer> xBuf = nil, y0Buf = nil;
    size_t total_vram_bytes = 0;
    std::string gpu_name;

    void init(const std::string& metal_path) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Silicon Metal GPU found!\n"); exit(1); }
        gpu_name = dev.name.UTF8String;
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Cannot open Metal shader: %s\n", metal_path.c_str()); exit(1); }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %s\n", err.localizedDescription.UTF8String); exit(1); }
        id<MTLFunction> fn_gemv = [lib newFunctionWithName:@"dipolar_e8_dense_gemv_metal"];
        id<MTLFunction> fn_ops  = [lib newFunctionWithName:@"dipolar_e8_transformer_ops_metal"];
        if (!fn_gemv || !fn_ops) { fprintf(stderr, "Missing Metal kernel entry point in %s\n", metal_path.c_str()); exit(1); }
        pso_gemv = [dev newComputePipelineStateWithFunction:fn_gemv error:&err];
        if (!pso_gemv) { fprintf(stderr, "Metal GEMV PSO error: %s\n", err.localizedDescription.UTF8String); exit(1); }
        pso_ops  = [dev newComputePipelineStateWithFunction:fn_ops error:&err];
        if (!pso_ops)  { fprintf(stderr, "Metal Ops PSO error: %s\n", err.localizedDescription.UTF8String); exit(1); }
        queue = [dev newCommandQueue];
        xBuf  = [dev newBufferWithLength:8192 * 4  options:MTLResourceStorageModeShared];
        y0Buf = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> alloc_bytes(size_t n_bytes) {
        size_t sz = std::max<size_t>(n_bytes, 16u);
        id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        memset(buf.contents, 0, sz);
        return buf;
    }

    id<MTLBuffer> upload_f32(const std::vector<float>& v) {
        if (v.empty()) return alloc_bytes(16);
        size_t sz = v.size() * sizeof(float);
        total_vram_bytes += sz;
        return [dev newBufferWithBytes:v.data() length:sz options:MTLResourceStorageModeShared];
    }

    MetalE8Matrix upload(const PackedE8Matrix& pm) {
        MetalE8Matrix m; m.M = pm.M; m.K = pm.K; m.bits = pm.bits; m.fwht_block = pm.fwht_block; m.sign_mask = pm.sign_mask;
        size_t bd = pm.data.size() * 4, bm = pm.meta.size() * 4, bc = pm.coset.size() * 4;
        m.data  = [dev newBufferWithBytes:pm.data.data()  length:bd options:MTLResourceStorageModeShared];
        m.meta  = [dev newBufferWithBytes:pm.meta.data()  length:bm options:MTLResourceStorageModeShared];
        m.coset = [dev newBufferWithBytes:pm.coset.data() length:bc options:MTLResourceStorageModeShared];
        total_vram_bytes += bd + bm + bc;
        return m;
    }

    // v1.4.0: Zero-copy Metal buffer directly over page-aligned mmap'd .e8bin region (0 extra RAM!)
    id<MTLBuffer> wrap_nocopy(const void* ptr, uint64_t nbytes) {
        uint64_t aligned = dipolar_cache::align_up(std::max<uint64_t>(nbytes, 16ull));
        total_vram_bytes += (size_t)nbytes;
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)ptr
                                                 length:(NSUInteger)aligned
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!b) b = [dev newBufferWithBytes:ptr length:(NSUInteger)std::max<uint64_t>(nbytes, 16ull) options:MTLResourceStorageModeShared];
        return b;
    }

    void encode_gemv(id<MTLComputeCommandEncoder> enc, const MetalE8Matrix& m,
                     id<MTLBuffer> inBuf, id<MTLBuffer> outBuf) {
        DenseE8Params p{m.M, m.K, m.bits, 1e-6f};
        [enc setComputePipelineState:pso_gemv];
        [enc setBuffer:m.data  offset:0 atIndex:0];
        [enc setBuffer:m.meta  offset:0 atIndex:1];
        [enc setBuffer:m.coset offset:0 atIndex:2];
        [enc setBuffer:inBuf   offset:0 atIndex:3];
        [enc setBuffer:outBuf  offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m.M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_ops(id<MTLComputeCommandEncoder> enc,
                    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
                    id<MTLBuffer> d, id<MTLBuffer> e, id<MTLBuffer> f, id<MTLBuffer> u,
                    const MetalOpsPush& pc, uint32_t gx) {
        [enc setComputePipelineState:pso_ops];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBuffer:d offset:0 atIndex:3];
        [enc setBuffer:e offset:0 atIndex:4];
        [enc setBuffer:f offset:0 atIndex:5];
        [enc setBuffer:u offset:0 atIndex:6];
        [enc setBytes:&pc length:sizeof(pc) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void gemv1(const MetalE8Matrix& m, const float* x, float* y) {
        @autoreleasepool {
            float* dst = (float*)xBuf.contents;
            memcpy(dst, x, (size_t)m.K * 4);
            if (m.fwht_block > 0u) fwht_vec_forward(dst, m.K, m.fwht_block, m.sign_mask);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemv(enc, m, xBuf, y0Buf);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            memcpy(y, y0Buf.contents, (size_t)m.M * 4);
        }
    }
};

struct LayerWeights {
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil, qkv_bias = nil;
    bool has_bias = false;
    MetalE8Matrix wq, wk, wv, wo, wgate, wup, wdown;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string gguf_path, metal_path = "shaders/dipolar_e8_dense_gemv.metal";
        std::string prompt = "Explain in two clear sentences how Apple Silicon unified memory runs local LLMs.";
        int bits = 4, fwht_block = 64, max_tokens = 128, ctx_len = 4096;
        float temp = 0.0f, top_p = 0.95f, repeat_penalty = 1.0f;
        bool run_selftest = false, run_selftest_ops = false, interactive = false, serve_stdio = false;
        bool no_cache = false, pack_only = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--selftest") run_selftest = true;
            else if (a == "--selftest-ops") run_selftest_ops = true;
            else if (a == "--interactive" || a == "-i") interactive = true;
            else if (a == "--serve-stdio") serve_stdio = true;
            else if (a == "--no-cache") no_cache = true;
            else if (a == "--pack-only") pack_only = true;
            else if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
            else if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
            else if (a == "--bits" && i + 1 < argc) bits = atoi(argv[++i]);
            else if (a == "--fwht" && i + 1 < argc) fwht_block = atoi(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) ctx_len = atoi(argv[++i]);
            else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (a == "--repeat-penalty" && i + 1 < argc) repeat_penalty = (float)atof(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        }
        if (run_selftest_ops) {
            // Live Metal GPU vs CPU FP32 reference selftest for dipolar_e8_transformer_ops_metal
            // Verifies op=0 (Dipolar RMSNorm+FWHT-64), op=2 (Bias+RoPE+KV), op=3 (GQA Attention),
            // op=4 (Overflow-proof SiLU+FWHT-64), and op=6 (GPU Argmax) on synthetic tensors.
            MetalEngine mtl; mtl.init(metal_path);
            const uint32_t n_heads = 4, n_kv = 2, hd = 16, D = n_heads * hd, kv_dim = n_kv * hd, max_seq = 4;
            const float eps = 1e-6f, theta = 10000.0f;
            const uint64_t sm = DIPOLAR_FWHT64_SIGN_MASK;
            const uint32_t slo = (uint32_t)(sm & 0xFFFFFFFFu), shi = (uint32_t)(sm >> 32u);

            std::vector<float> hx(D), hw(D), hq(D), hk(kv_dim), hv(kv_dim), hbias(D + 2u * kv_dim);
            for (uint32_t i = 0; i < D; ++i) { hx[i] = sinf((float)i * 0.23f) * 1.5f; hw[i] = 0.8f + 0.2f * cosf((float)i * 0.17f); hq[i] = cosf((float)i * 0.11f); }
            for (uint32_t i = 0; i < kv_dim; ++i) { hk[i] = sinf((float)i * 0.31f); hv[i] = cosf((float)i * 0.19f); }
            for (uint32_t i = 0; i < hbias.size(); ++i) hbias[i] = 0.05f * sinf((float)i * 0.07f);

            // 1. CPU reference for op=0 (Dipolar RMSNorm + FWHT-64)
            std::vector<float> ref_norm(D);
            float ss = 0.0f; for (float v : hx) ss += v * v;
            float ms = ss / (float)D, inv_rms = sqrtf(ms) / (ms + eps * eps);
            for (uint32_t i = 0; i < D; ++i) ref_norm[i] = hx[i] * inv_rms * hw[i];
            fwht_vec_forward(ref_norm.data(), D, 64u, sm);

            // 2. CPU reference for op=2 + op=3 (pos=0 then pos=1 with NeoX RoPE + GQA Attention)
            std::vector<float> ref_kc(max_seq * kv_dim, 0.0f), ref_vc(max_seq * kv_dim, 0.0f), ref_att(D, 0.0f);
            auto cpu_rope_neox = [&](std::vector<float>& vec, uint32_t nh, uint32_t pos) {
                uint32_t half = hd / 2u;
                for (uint32_t h = 0; h < nh; ++h)
                    for (uint32_t i = 0; i < half; ++i) {
                        float ang = (float)pos / powf(theta, (float)(2u * i) / (float)hd);
                        float c = cosf(ang), s = sinf(ang), x0 = vec[h * hd + i], x1 = vec[h * hd + i + half];
                        vec[h * hd + i] = x0 * c - x1 * s; vec[h * hd + i + half] = x0 * s + x1 * c;
                    }
            };
            std::vector<float> cq, ck, cv;
            for (uint32_t pos = 0; pos < 2u; ++pos) {
                cq = hq; ck = hk; cv = hv;
                for (uint32_t i = 0; i < D; ++i) cq[i] += hbias[i];
                for (uint32_t i = 0; i < kv_dim; ++i) { ck[i] += hbias[D + i]; cv[i] += hbias[D + kv_dim + i]; }
                cpu_rope_neox(cq, n_heads, pos); cpu_rope_neox(ck, n_kv, pos);
                memcpy(ref_kc.data() + pos * kv_dim, ck.data(), kv_dim * 4);
                memcpy(ref_vc.data() + pos * kv_dim, cv.data(), kv_dim * 4);
            }
            for (uint32_t h = 0; h < n_heads; ++h) {
                uint32_t kvh = h / (n_heads / n_kv);
                float sc[2];
                for (uint32_t t = 0; t < 2u; ++t) {
                    float d = 0.0f; for (uint32_t i = 0; i < hd; ++i) d += cq[h * hd + i] * ref_kc[t * kv_dim + kvh * hd + i];
                    sc[t] = d / sqrtf((float)hd);
                }
                float mx = std::max(sc[0], sc[1]);
                float e0 = expf(sc[0] - mx), e1 = expf(sc[1] - mx), invs = 1.0f / (e0 + e1);
                for (uint32_t i = 0; i < hd; ++i)
                    ref_att[h * hd + i] = (e0 * ref_vc[0 * kv_dim + kvh * hd + i] + e1 * ref_vc[1 * kv_dim + kvh * hd + i]) * invs;
            }

            // 3. CPU reference for op=4 (Overflow-proof SiLU * Up + FWHT-64, incl. +/-80 extremes)
            std::vector<float> hgate(D), hup(D), ref_silu(D);
            for (uint32_t i = 0; i < D; ++i) { hgate[i] = (i == 0) ? -80.0f : ((i == 1) ? 80.0f : sinf((float)i * 0.29f) * 3.0f); hup[i] = cosf((float)i * 0.13f); }
            for (uint32_t i = 0; i < D; ++i) {
                float g = hgate[i], ex = expf(-fabsf(g));
                float sig = (g >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
                ref_silu[i] = (g * sig) * hup[i];
            }
            fwht_vec_forward(ref_silu.data(), D, 64u, sm);

            // 4. Synthetic logits for op=6 (GPU Argmax -> exact index 317)
            const uint32_t V = 512, target_idx = 317;
            std::vector<float> hlogits(V);
            for (uint32_t i = 0; i < V; ++i) hlogits[i] = -2.0f + sinf((float)i * 0.17f);
            hlogits[target_idx] = 9.75f;

            // Execute all ops on Metal GPU
            id<MTLBuffer> bx = mtl.upload_f32(hx), bw = mtl.upload_f32(hw), bnorm = mtl.alloc_bytes(D * 4);
            id<MTLBuffer> bq = mtl.alloc_bytes(D * 4), bk = mtl.alloc_bytes(kv_dim * 4), bv = mtl.alloc_bytes(kv_dim * 4);
            id<MTLBuffer> bbias = mtl.upload_f32(hbias), bkc = mtl.alloc_bytes(max_seq * kv_dim * 4), bvc = mtl.alloc_bytes(max_seq * kv_dim * 4);
            id<MTLBuffer> batt = mtl.alloc_bytes(D * 4), bgate = mtl.upload_f32(hgate), bup = mtl.upload_f32(hup);
            id<MTLBuffer> blog = mtl.upload_f32(hlogits), bdm = mtl.alloc_bytes(64), bu32 = mtl.alloc_bytes(16);

            auto run_one = [&](auto fn) {
                id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };
            run_one([&](id<MTLComputeCommandEncoder> enc) {
                mtl.encode_ops(enc, bx, bw, bnorm, bdm, bdm, bdm, bu32, MetalOpsPush{0u, D, 64u, 0u, 0u, eps, slo, shi}, 1u);
                mtl.encode_ops(enc, bgate, bup, bdm, bdm, bdm, bdm, bu32, MetalOpsPush{4u, D, 64u, 0u, 0u, 0.0f, slo, shi}, 1u);
                mtl.encode_ops(enc, blog, bdm, bdm, bdm, bdm, bdm, bu32, MetalOpsPush{6u, V, 0u, 0u, 0u, 0.0f, 0u, 0u}, 1u);
            });
            for (uint32_t pos = 0; pos < 2u; ++pos) {
                memcpy(bq.contents, hq.data(), D * 4);
                memcpy(bk.contents, hk.data(), kv_dim * 4);
                memcpy(bv.contents, hv.data(), kv_dim * 4);
                run_one([&](id<MTLComputeCommandEncoder> enc) {
                    mtl.encode_ops(enc, bq, bk, bv, bkc, bvc, bbias, bu32, MetalOpsPush{2u, n_heads, n_kv, hd, pos, theta, 3u, 0u}, 1u);
                    if (pos == 1u)
                        mtl.encode_ops(enc, bq, bkc, bvc, batt, bdm, bdm, bu32, MetalOpsPush{3u, n_heads, n_kv, hd, pos, 0.0f, 0u, 0u}, n_heads);
                });
            }

            auto max_diff = [](const float* a, const float* b, uint32_t n, int& nf) {
                float md = 0.0f;
                for (uint32_t i = 0; i < n; ++i) { if (!std::isfinite(a[i])) nf++; md = std::max(md, fabsf(a[i] - b[i])); }
                return md;
            };
            int nf = 0;
            float err_norm = max_diff((const float*)bnorm.contents, ref_norm.data(), D, nf);
            float err_att  = max_diff((const float*)batt.contents,  ref_att.data(),  D, nf);
            float err_silu = max_diff((const float*)bgate.contents, ref_silu.data(), D, nf);
            uint32_t got_idx = ((const uint32_t*)bu32.contents)[0];
            nf += (int)((const uint32_t*)bu32.contents)[1];
            printf("[Metal Selftest-Ops] %s | RMSNorm+FWHT=%.2e | RoPE+GQA=%.2e | SiLU+FWHT=%.2e | Argmax=%u (exp %u) | NaN=%d\n",
                   mtl.gpu_name.c_str(), err_norm, err_att, err_silu, got_idx, target_idx, nf);
            if (nf != 0 || err_norm > 1e-4f || err_att > 5e-3f || err_silu > 1e-4f || got_idx != target_idx) {
                fprintf(stderr, "[Metal Selftest-Ops] FAIL!\n"); return 1;
            }
            printf("[Metal Selftest-Ops] PASS: All Metal GPU-Resident Transformer ops match CPU FP32 reference!\n");
            if (!run_selftest) return 0;
        }
        if (run_selftest) {
            // Live Metal GPU vs CPU FP32 reference selftest (64x128, 4-bit & 3-bit, FWHT-64, 0 NaN)
            MetalEngine mtl; mtl.init(metal_path);
            const uint32_t M = 64, K = 128;
            std::vector<float> W(M * K), x(K), y_ref(M), y_gpu(M);
            for (uint32_t i = 0; i < M * K; ++i) W[i] = sinf((float)i * 0.137f) * 0.5f + cosf((float)i * 0.041f) * 0.3f;
            for (uint32_t r = 0; r < M; ++r) W[r * K + (r * 7u) % K] *= 8.0f;
            for (uint32_t i = 0; i < K; ++i) x[i] = cosf((float)i * 0.073f);
            for (uint32_t r = 0; r < M; ++r) {
                float acc = 0.0f; for (uint32_t j = 0; j < K; ++j) acc += W[r * K + j] * x[j]; y_ref[r] = acc;
            }
            for (uint32_t b : {4u, 3u}) {
                auto pm = pack_dense_e8(W.data(), M, K, b, 64u, DIPOLAR_FWHT64_SIGN_MASK);
                auto gm = mtl.upload(pm);
                mtl.gemv1(gm, x.data(), y_gpu.data());
                double dot = 0.0, nr = 0.0, ng = 0.0; int nf = 0;
                for (uint32_t r = 0; r < M; ++r) {
                    if (!std::isfinite(y_gpu[r])) nf++;
                    dot += (double)y_ref[r] * y_gpu[r]; nr += (double)y_ref[r] * y_ref[r]; ng += (double)y_gpu[r] * y_gpu[r];
                }
                double cos_sim = dot / (sqrt(nr * ng) + 1e-12);
                double min_cos = (b == 4u) ? 0.990 : 0.940;
                printf("[Metal Selftest] %s | Dense E8 %u-bit + FWHT-64 (64x128) | CosSim=%.5f (min %.3f) | NaN=%d\n",
                       mtl.gpu_name.c_str(), b, cos_sim, min_cos, nf);
                if (nf != 0 || cos_sim < min_cos) { fprintf(stderr, "[Metal Selftest] FAIL!\n"); return 1; }
            }
            printf("[Metal Selftest] PASS: Live Apple Metal GPU GEMV + 1-CommandBuffer Ops PSO verified!\n");
            return 0;
        }
        if (fwht_block != 64 && fwht_block != 0) {
            fprintf(stderr, "Error: GPU-resident Metal engine only supports --fwht 64 or --fwht 0 (got %d).\n", fwht_block);
            return 1;
        }
        uint32_t ubits = (bits == 2) ? 2u : ((bits == 3) ? 3u : 4u);
        float bpw = (ubits == 4) ? 4.625f : ((ubits == 3) ? 3.625f : 2.625f);
        uint32_t fw = (uint32_t)fwht_block;
        uint64_t sm = (fw == 64u) ? DIPOLAR_FWHT64_SIGN_MASK : 0ULL;
        uint32_t slo = (uint32_t)(sm & 0xFFFFFFFFu), shi = (uint32_t)(sm >> 32u);

        MetalEngine mtl; mtl.init(metal_path);
        if (!serve_stdio)
            printf("[Metal 1-Submit] Apple Silicon GPU: %s | Dense E8 %u-bit (%.3f bpw, FWHT-%u, 0 B LUT)\n",
                   mtl.gpu_name.c_str(), ubits, bpw, fw);

        GGUFModel m;
        ByteBPE bpe;
        std::vector<LayerWeights> lw;
        id<MTLBuffer> d_out_norm = nil, d_tok_embd_fp16 = nil;
        MetalE8Matrix lm_head;
        bool is_neox = true;
        int D = 0, H = 0, hd = 0, kv_dim = 0;

        struct stat gguf_st{};
        uint64_t gguf_size = (stat(gguf_path.c_str(), &gguf_st) == 0) ? (uint64_t)gguf_st.st_size : 0ull;
        std::string cache_path = dipolar_cache::default_cache_path(gguf_path, ubits, fw);

        void* mmap_base = nullptr;
        size_t mmap_len = 0;
        bool loaded_from_cache = false;
        auto t_pack0 = std::chrono::high_resolution_clock::now();

        if (!no_cache && !pack_only) {
            int fd = open(cache_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                struct stat cst{};
                if (fstat(fd, &cst) == 0 && cst.st_size > (off_t)sizeof(dipolar_cache::E8BinHeader)) {
                    void* ptr = mmap(nullptr, (size_t)cst.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (ptr != MAP_FAILED) {
                        const auto* hdr = (const dipolar_cache::E8BinHeader*)ptr;
                        if (hdr->magic == dipolar_cache::E8BIN_MAGIC &&
                            hdr->version == dipolar_cache::E8BIN_VERSION &&
                            hdr->bits == ubits && hdr->fwht_block == fw &&
                            (gguf_size == 0ull || hdr->source_gguf_size == gguf_size)) {
                            mmap_base = ptr;
                            mmap_len = (size_t)cst.st_size;
                            m.n_layers = (int)hdr->n_layers; m.dim = (int)hdr->dim; m.hidden_dim = (int)hdr->hidden_dim;
                            m.n_heads = (int)hdr->n_heads; m.n_kv_heads = (int)hdr->n_kv_heads;
                            m.vocab_size = (int)hdr->vocab_size; m.eos_token_id = hdr->eos_token_id;
                            m.rope_theta = hdr->rope_theta; m.rms_eps = hdr->rms_eps;
                            is_neox = (hdr->is_neox != 0u);
                            D = m.dim; H = m.hidden_dim; hd = D / m.n_heads; kv_dim = m.n_kv_heads * hd;
                            lw.resize(m.n_layers);

                            const auto* ents = (const dipolar_cache::E8BinEntry*)((const uint8_t*)ptr + sizeof(dipolar_cache::E8BinHeader));
                            auto set_mat = [&](MetalE8Matrix& mat, uint32_t M_r, uint32_t K_c, id<MTLBuffer> buf, int sub) {
                                mat.M = M_r; mat.K = K_c; mat.bits = ubits; mat.fwht_block = fw; mat.sign_mask = sm;
                                if (sub == 0) mat.data = buf; else if (sub == 1) mat.meta = buf; else mat.coset = buf;
                            };
                            for (uint32_t ei = 0; ei < hdr->entry_count; ++ei) {
                                const auto& e = ents[ei];
                                const uint8_t* ep = (const uint8_t*)ptr + e.offset;
                                if (e.kind == dipolar_cache::TK_VOCAB_BLOB) {
                                    std::vector<std::pair<std::string, int>> merges;
                                    dipolar_cache::decode_vocab_blob(ep, (size_t)e.nbytes, m.vocab, merges);
                                    for (size_t vi = 0; vi < m.vocab.size(); ++vi) m.token_to_id[m.vocab[vi]] = (int)vi;
                                    m.merge_rank.reserve(merges.size());
                                    for (const auto& kv : merges) m.merge_rank[kv.first] = kv.second;
                                } else if (e.kind == dipolar_cache::TK_TOK_EMBD_F16) {
                                    d_tok_embd_fp16 = mtl.wrap_nocopy(ep, e.nbytes);
                                } else if (e.kind == dipolar_cache::TK_OUT_NORM_F32) {
                                    d_out_norm = mtl.wrap_nocopy(ep, e.nbytes);
                                } else if (e.kind >= dipolar_cache::TK_LM_DATA && e.kind <= dipolar_cache::TK_LM_COSET) {
                                    set_mat(lm_head, (uint32_t)m.vocab_size, (uint32_t)D, mtl.wrap_nocopy(ep, e.nbytes), (int)(e.kind - dipolar_cache::TK_LM_DATA));
                                } else if (e.layer >= 0 && e.layer < m.n_layers) {
                                    auto& L = lw[e.layer];
                                    id<MTLBuffer> b = mtl.wrap_nocopy(ep, e.nbytes);
                                    if (e.kind == dipolar_cache::TK_ATTN_NORM) L.attn_norm = b;
                                    else if (e.kind == dipolar_cache::TK_FFN_NORM) L.ffn_norm = b;
                                    else if (e.kind == dipolar_cache::TK_QKV_BIAS) { L.qkv_bias = b; L.has_bias = true; }
                                    else if (e.kind <= dipolar_cache::TK_WQ_COSET) set_mat(L.wq, D, D, b, (int)(e.kind - dipolar_cache::TK_WQ_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WK_COSET) set_mat(L.wk, kv_dim, D, b, (int)(e.kind - dipolar_cache::TK_WK_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WV_COSET) set_mat(L.wv, kv_dim, D, b, (int)(e.kind - dipolar_cache::TK_WV_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WO_COSET) set_mat(L.wo, D, D, b, (int)(e.kind - dipolar_cache::TK_WO_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WG_COSET) set_mat(L.wgate, H, D, b, (int)(e.kind - dipolar_cache::TK_WG_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WU_COSET) set_mat(L.wup, H, D, b, (int)(e.kind - dipolar_cache::TK_WU_DATA));
                                    else if (e.kind <= dipolar_cache::TK_WD_COSET) set_mat(L.wdown, D, H, b, (int)(e.kind - dipolar_cache::TK_WD_DATA));
                                }
                            }
                            loaded_from_cache = (d_tok_embd_fp16 != nil && d_out_norm != nil && lm_head.data != nil);
                        }
                        if (!loaded_from_cache) munmap(ptr, (size_t)cst.st_size);
                    }
                }
                close(fd);
            }
        }

        if (!loaded_from_cache) {
            if (!m.load_header(gguf_path)) { fprintf(stderr, "Failed to load GGUF: %s\n", gguf_path.c_str()); return 1; }
            is_neox = (m.arch == "qwen2" || m.arch == "qwen3");
            D = m.dim; H = m.hidden_dim; hd = D / m.n_heads; kv_dim = m.n_kv_heads * hd;

            auto tok_embd = m.load_tensor_fp32("token_embd.weight");
            auto out_norm = m.load_tensor_fp32("output_norm.weight");
            if (!pack_only) d_out_norm = mtl.upload_f32(out_norm);

            // Prepare optional .e8bin cache storage while packing
            struct HeldLayer {
                std::vector<float> an, fn, qkv;
                PackedE8Matrix wq, wk, wv, wo, wg, wu, wd;
            };
            std::vector<HeldLayer> held(!no_cache ? m.n_layers : 0);
            lw.resize(m.n_layers);

            for (int l = 0; l < m.n_layers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                auto an = m.load_tensor_fp32(p + "attn_norm.weight");
                auto fn = m.load_tensor_fp32(p + "ffn_norm.weight");
                std::vector<float> qkv;
                bool hb = false;
                if (m.tensors.count(p + "attn_q.bias")) {
                    auto qb = m.load_tensor_fp32(p + "attn_q.bias");
                    auto kb = m.load_tensor_fp32(p + "attn_k.bias");
                    auto vb = m.load_tensor_fp32(p + "attn_v.bias");
                    qkv.reserve((size_t)D + 2u * kv_dim);
                    qkv.insert(qkv.end(), qb.begin(), qb.end());
                    qkv.insert(qkv.end(), kb.begin(), kb.end());
                    qkv.insert(qkv.end(), vb.begin(), vb.end());
                    hb = true;
                }
                auto pq = pack_dense_e8(m.load_tensor_fp32(p + "attn_q.weight").data(), D, D, ubits, fw, sm);
                auto pk = pack_dense_e8(m.load_tensor_fp32(p + "attn_k.weight").data(), kv_dim, D, ubits, fw, sm);
                auto pv = pack_dense_e8(m.load_tensor_fp32(p + "attn_v.weight").data(), kv_dim, D, ubits, fw, sm);
                auto po = pack_dense_e8(m.load_tensor_fp32(p + "attn_output.weight").data(), D, D, ubits, fw, sm);
                auto pg = pack_dense_e8(m.load_tensor_fp32(p + "ffn_gate.weight").data(), H, D, ubits, fw, sm);
                auto pu = pack_dense_e8(m.load_tensor_fp32(p + "ffn_up.weight").data(), H, D, ubits, fw, sm);
                auto pd = pack_dense_e8(m.load_tensor_fp32(p + "ffn_down.weight").data(), D, H, ubits, fw, sm);

                if (!pack_only) {
                    lw[l].attn_norm = mtl.upload_f32(an);
                    lw[l].ffn_norm  = mtl.upload_f32(fn);
                    if (hb) { lw[l].qkv_bias = mtl.upload_f32(qkv); lw[l].has_bias = true; }
                    lw[l].wq = mtl.upload(pq); lw[l].wk = mtl.upload(pk); lw[l].wv = mtl.upload(pv);
                    lw[l].wo = mtl.upload(po); lw[l].wgate = mtl.upload(pg); lw[l].wup = mtl.upload(pu); lw[l].wdown = mtl.upload(pd);
                }
                if (!no_cache) {
                    held[l] = {std::move(an), std::move(fn), std::move(qkv),
                               std::move(pq), std::move(pk), std::move(pv), std::move(po), std::move(pg), std::move(pu), std::move(pd)};
                }
            }

            std::vector<float> lm_w = m.tensors.count("output.weight") ? m.load_tensor_fp32("output.weight") : tok_embd;
            auto plm = pack_dense_e8(lm_w.data(), (uint32_t)m.vocab_size, (uint32_t)D, ubits, fw, sm);
            lm_w.clear(); lm_w.shrink_to_fit();
            if (!pack_only) lm_head = mtl.upload(plm);

            std::vector<uint16_t> tok_embd_fp16(tok_embd.size());
            for (size_t i = 0; i < tok_embd.size(); ++i) tok_embd_fp16[i] = fp32_to_fp16(tok_embd[i]);
            tok_embd.clear(); tok_embd.shrink_to_fit();
            if (!pack_only) {
                mtl.total_vram_bytes += tok_embd_fp16.size() * 2;
                d_tok_embd_fp16 = [mtl.dev newBufferWithBytes:tok_embd_fp16.data()
                                                       length:tok_embd_fp16.size() * 2
                                                      options:MTLResourceStorageModeShared];
            }

            if (!no_cache) {
                std::vector<std::pair<std::string, int>> merges(m.merge_rank.begin(), m.merge_rank.end());
                auto vblob = dipolar_cache::encode_vocab_blob(m.vocab, merges);
                dipolar_cache::E8BinHeader hdr{};
                hdr.bits = ubits; hdr.fwht_block = fw;
                hdr.n_layers = (uint32_t)m.n_layers; hdr.dim = (uint32_t)D; hdr.hidden_dim = (uint32_t)H;
                hdr.n_heads = (uint32_t)m.n_heads; hdr.n_kv_heads = (uint32_t)m.n_kv_heads;
                hdr.vocab_size = (uint32_t)m.vocab_size; hdr.eos_token_id = m.eos_token_id;
                hdr.is_neox = is_neox ? 1u : 0u; hdr.rope_theta = m.rope_theta; hdr.rms_eps = m.rms_eps;
                hdr.source_gguf_size = gguf_size;

                std::vector<dipolar_cache::CacheWriteBlob> blobs;
                blobs.push_back({dipolar_cache::TK_VOCAB_BLOB, -1, vblob.data(), vblob.size()});
                blobs.push_back({dipolar_cache::TK_TOK_EMBD_F16, -1, tok_embd_fp16.data(), tok_embd_fp16.size() * 2});
                blobs.push_back({dipolar_cache::TK_OUT_NORM_F32, -1, out_norm.data(), out_norm.size() * 4});
                blobs.push_back({dipolar_cache::TK_LM_DATA, -1, plm.data.data(), plm.data.size() * 4});
                blobs.push_back({dipolar_cache::TK_LM_META, -1, plm.meta.data(), plm.meta.size() * 4});
                blobs.push_back({dipolar_cache::TK_LM_COSET, -1, plm.coset.data(), plm.coset.size() * 4});
                auto push_mat = [&](int li, uint32_t k0, const PackedE8Matrix& pm) {
                    blobs.push_back({k0, li, pm.data.data(), pm.data.size() * 4});
                    blobs.push_back({k0 + 1u, li, pm.meta.data(), pm.meta.size() * 4});
                    blobs.push_back({k0 + 2u, li, pm.coset.data(), pm.coset.size() * 4});
                };
                for (int l = 0; l < m.n_layers; ++l) {
                    blobs.push_back({dipolar_cache::TK_ATTN_NORM, l, held[l].an.data(), held[l].an.size() * 4});
                    blobs.push_back({dipolar_cache::TK_FFN_NORM,  l, held[l].fn.data(), held[l].fn.size() * 4});
                    if (!held[l].qkv.empty())
                        blobs.push_back({dipolar_cache::TK_QKV_BIAS, l, held[l].qkv.data(), held[l].qkv.size() * 4});
                    push_mat(l, dipolar_cache::TK_WQ_DATA, held[l].wq);
                    push_mat(l, dipolar_cache::TK_WK_DATA, held[l].wk);
                    push_mat(l, dipolar_cache::TK_WV_DATA, held[l].wv);
                    push_mat(l, dipolar_cache::TK_WO_DATA, held[l].wo);
                    push_mat(l, dipolar_cache::TK_WG_DATA, held[l].wg);
                    push_mat(l, dipolar_cache::TK_WU_DATA, held[l].wu);
                    push_mat(l, dipolar_cache::TK_WD_DATA, held[l].wd);
                }
                if (dipolar_cache::write_e8bin(cache_path, hdr, blobs) && !serve_stdio) {
                    printf("[Cache] Saved zero-copy .e8bin -> %s\n", cache_path.c_str());
                }
            }
            if (pack_only) return 0;
        }

        double pack_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_pack0).count();
        int max_seq = std::max(ctx_len, max_tokens + 256);
        int kv_half = kv_dim >> 1;
        if (!serve_stdio)
            printf("[Unified RAM] %s in %.2fs | Total Mapped E8+FP16 Embd: %.2f MiB | FP16 KV Ctx: %d (0 B LUT)\n",
                   loaded_from_cache ? "Zero-Copy mmap (.e8bin)" : "Packed from GGUF",
                   pack_s, (double)mtl.total_vram_bytes / (1024.0 * 1024.0), max_seq);

        // 100% GPU-Resident scratch + FP16 KV-cache buffers in Apple Silicon Unified Memory
        id<MTLBuffer> d_x       = mtl.alloc_bytes((size_t)D * 4);
        id<MTLBuffer> d_xb      = mtl.alloc_bytes((size_t)D * 4);
        id<MTLBuffer> d_q       = mtl.alloc_bytes((size_t)D * 4);
        id<MTLBuffer> d_k       = mtl.alloc_bytes((size_t)kv_dim * 4);
        id<MTLBuffer> d_v       = mtl.alloc_bytes((size_t)kv_dim * 4);
        id<MTLBuffer> d_att     = mtl.alloc_bytes((size_t)D * 4);
        id<MTLBuffer> d_hb      = mtl.alloc_bytes((size_t)H * 4);
        id<MTLBuffer> d_hb2     = mtl.alloc_bytes((size_t)H * 4);
        id<MTLBuffer> d_logits  = mtl.alloc_bytes((size_t)m.vocab_size * 4);
        id<MTLBuffer> d_kcache  = mtl.alloc_bytes((size_t)m.n_layers * max_seq * kv_dim * 2); // FP16 KV-cache (2x smaller!)
        id<MTLBuffer> d_vcache  = mtl.alloc_bytes((size_t)m.n_layers * max_seq * kv_dim * 2);
        id<MTLBuffer> d_dummy   = mtl.alloc_bytes(64);
        id<MTLBuffer> d_out_u32 = mtl.alloc_bytes(520 * 4);
        int nf = 0;
        uint64_t rng_state = 0xD1A01A5E81234567ULL;
        std::vector<int> recent_tokens;

        auto sample_top256 = [&](float r_temp, float r_topp, float r_rep) -> int {
            const uint32_t* res = (const uint32_t*)d_out_u32.contents;
            if (r_temp <= 1e-5f && r_rep <= 1.0001f) return (int)res[0];
            struct Cand { int id; float val; };
            Cand cs[256];
            for (int i = 0; i < 256; ++i) {
                int tid = (int)res[2 + i];
                float v = 0.0f; memcpy(&v, &res[258 + i], 4);
                if (r_rep > 1.0001f) {
                    for (int r : recent_tokens) {
                        if (r == tid) { v = (v > 0.0f) ? (v / r_rep) : (v * r_rep); break; }
                    }
                }
                cs[i] = {tid, v};
            }
            std::sort(cs, cs + 256, [](const Cand& a, const Cand& b) { return a.val > b.val; });
            if (r_temp <= 1e-5f) return cs[0].id;
            float mx = cs[0].val, inv_t = 1.0f / r_temp, sum = 0.0f;
            float probs[256];
            for (int i = 0; i < 256; ++i) { probs[i] = expf((cs[i].val - mx) * inv_t); sum += probs[i]; }
            float inv_s = 1.0f / std::max(sum, 1e-12f);
            for (int i = 0; i < 256; ++i) probs[i] *= inv_s;
            float cum = 0.0f; int cut = 256;
            for (int i = 0; i < 256; ++i) { cum += probs[i]; if (cum >= r_topp) { cut = i + 1; break; } }
            rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
            float r = (float)(rng_state & 0xFFFFFFu) / (float)0x1000000u * cum;
            float acc = 0.0f;
            for (int i = 0; i < cut; ++i) { acc += probs[i]; if (r <= acc) return cs[i].id; }
            return cs[0].id;
        };

        auto forward_1submit = [&](int tok_id, int pos, bool need_argmax, bool export_top256 = false) -> int {
            @autoreleasepool {
                uint32_t* out_u32 = (uint32_t*)d_out_u32.contents;
                out_u32[0] = 0u; out_u32[1] = 0u;

                id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                // op=8: Zero-copy GPU FP16 embedding lookup directly from mmap'd Unified Memory!
                mtl.encode_ops(enc, d_tok_embd_fp16, d_x, d_dummy, d_dummy, d_dummy, d_dummy, d_out_u32,
                               MetalOpsPush{8u, (uint32_t)D, (uint32_t)tok_id, 0u, 0u, 0.0f, 0u, 0u},
                               ((uint32_t)D + 255u) / 256u);

                for (int l = 0; l < m.n_layers; ++l) {
                    const auto& L = lw[l];
                    uint32_t kv_layer = (uint32_t)((size_t)l * (size_t)max_seq * (size_t)kv_half);
                    // 1. Dipolar RMSNorm + FWHT-64: d_x -> d_xb
                    mtl.encode_ops(enc, d_x, L.attn_norm, d_xb, d_dummy, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{0u, (uint32_t)D, fw, 0u, 0u, m.rms_eps, slo, shi}, 1u);
                    // 2. Q / K / V Dense E8 GEMV
                    mtl.encode_gemv(enc, L.wq, d_xb, d_q);
                    mtl.encode_gemv(enc, L.wk, d_xb, d_k);
                    mtl.encode_gemv(enc, L.wv, d_xb, d_v);
                    // 3. Bias + RoPE (NeoX/Llama) + FP16 KV-cache write
                    uint32_t rope_flags = (L.has_bias ? 1u : 0u) | (is_neox ? 2u : 0u);
                    mtl.encode_ops(enc, d_q, d_k, d_v, d_kcache, d_vcache, L.has_bias ? L.qkv_bias : d_dummy, d_out_u32,
                                   MetalOpsPush{2u, (uint32_t)m.n_heads, (uint32_t)m.n_kv_heads, (uint32_t)hd, (uint32_t)pos,
                                                m.rope_theta, rope_flags, kv_layer}, 1u);
                    // 4. Online Streaming GQA Attention over FP16 KV-cache (1 threadgroup per query head)
                    mtl.encode_ops(enc, d_q, d_kcache, d_vcache, d_att, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{3u, (uint32_t)m.n_heads, (uint32_t)m.n_kv_heads, (uint32_t)hd, (uint32_t)pos,
                                                0.0f, 0u, kv_layer}, (uint32_t)m.n_heads);
                    // 5. Optional FWHT-64 on d_att before W_o
                    if (fw == 64u) {
                        mtl.encode_ops(enc, d_att, d_dummy, d_dummy, d_dummy, d_dummy, d_dummy, d_out_u32,
                                       MetalOpsPush{7u, (uint32_t)D, 64u, 0u, 0u, 0.0f, slo, shi},
                                       ((uint32_t)D + 255u) / 256u);
                    }
                    // 6. Output projection W_o
                    mtl.encode_gemv(enc, L.wo, d_att, d_xb);
                    // 7. Fused Residual Add + FFN Dipolar RMSNorm + FWHT-64
                    mtl.encode_ops(enc, d_x, L.ffn_norm, d_xb, d_xb, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{1u, (uint32_t)D, fw, 0u, 0u, m.rms_eps, slo, shi}, 1u);
                    // 8. Gate / Up Dense E8 GEMV
                    mtl.encode_gemv(enc, L.wgate, d_xb, d_hb);
                    mtl.encode_gemv(enc, L.wup,   d_xb, d_hb2);
                    // 9. Fused Overflow-Proof SiLU * Up + FWHT-64
                    mtl.encode_ops(enc, d_hb, d_hb2, d_dummy, d_dummy, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{4u, (uint32_t)H, fw, 0u, 0u, 0.0f, slo, shi},
                                   ((uint32_t)H + 255u) / 256u);
                    // 10. Down projection W_down
                    mtl.encode_gemv(enc, L.wdown, d_hb, d_xb);
                    // 11. Residual Add + Atomic NaN check
                    mtl.encode_ops(enc, d_x, d_xb, d_dummy, d_dummy, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{5u, (uint32_t)D, 0u, 0u, 0u, 0.0f, 0u, 0u},
                                   ((uint32_t)D + 255u) / 256u);
                }

                if (need_argmax) {
                    mtl.encode_ops(enc, d_x, d_out_norm, d_xb, d_dummy, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{0u, (uint32_t)D, fw, 0u, 0u, m.rms_eps, slo, shi}, 1u);
                    mtl.encode_gemv(enc, lm_head, d_xb, d_logits);
                    mtl.encode_ops(enc, d_logits, d_dummy, d_dummy, d_dummy, d_dummy, d_dummy, d_out_u32,
                                   MetalOpsPush{6u, (uint32_t)m.vocab_size, export_top256 ? 1u : 0u, 0u, 0u, 0.0f, 0u, 0u}, 1u);
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                nf += (int)out_u32[1];
                return (int)out_u32[0];
            }
        };

        int cur_pos = 0;

        if (serve_stdio) {
            printf("READY %d %.2f %s\n", max_seq, (double)mtl.total_vram_bytes / (1024.0 * 1024.0), mtl.gpu_name.c_str());
            fflush(stdout);
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line == "QUIT") break;
                if (line.rfind("REQ ", 0) != 0) continue;
                std::istringstream iss(line.substr(4));
                int rst = 1, mtok = 256;
                float r_temp = 0.0f, r_topp = 0.95f, r_rep = 1.0f;
                std::string hex_prompt;
                iss >> rst >> mtok >> r_temp >> r_topp >> r_rep >> hex_prompt;
                if (rst) { cur_pos = 0; recent_tokens.clear(); }
                auto turn_ids = bpe.encode(mtl_from_hex(hex_prompt), m);
                if (cur_pos > 0 && cur_pos + (int)turn_ids.size() + 32 >= max_seq) { cur_pos = 0; recent_tokens.clear(); }
                bool use_samp = (r_temp > 1e-5f || r_rep > 1.0001f);
                nf = 0;
                auto t_p0 = std::chrono::high_resolution_clock::now();
                int next_id = 0;
                for (size_t i = 0; i < turn_ids.size(); ++i) {
                    if (cur_pos >= max_seq - 1) break;
                    bool is_last = (i + 1 == turn_ids.size());
                    next_id = forward_1submit(turn_ids[i], cur_pos++, is_last, is_last && use_samp);
                }
                if (use_samp && !turn_ids.empty()) next_id = sample_top256(r_temp, r_topp, r_rep);
                double prefill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_p0).count();
                int gen_count = 0;
                auto t_g0 = std::chrono::high_resolution_clock::now();
                for (int step = 0; step < mtok; ++step) {
                    if (next_id == m.eos_token_id || cur_pos >= max_seq - 1) break;
                    std::string piece = bpe.decode_token(next_id, m);
                    if (!piece.empty()) { printf("TOK %s\n", mtl_to_hex(piece).c_str()); fflush(stdout); }
                    recent_tokens.push_back(next_id);
                    if (recent_tokens.size() > 64) recent_tokens.erase(recent_tokens.begin());
                    gen_count++;
                    next_id = forward_1submit(next_id, cur_pos++, true, use_samp);
                    if (use_samp) next_id = sample_top256(r_temp, r_topp, r_rep);
                }
                double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_g0).count();
                printf("END %zu %d %.2f %.2f %d %d %d\n", turn_ids.size(), gen_count,
                       turn_ids.size() / std::max(prefill_s, 1e-6), gen_count / std::max(gen_s, 1e-6),
                       cur_pos, max_seq, nf);
                fflush(stdout);
            }
            return 0;
        }

        auto run_turn = [&](const std::string& user_msg) {
            std::string turn_str = (cur_pos == 0)
                ? ("<|im_start|>system\nYou are a concise AI assistant.<|im_end|>\n"
                   "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n")
                : ("<|im_end|>\n<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n");
            auto turn_ids = bpe.encode(turn_str, m);
            if (cur_pos > 0 && cur_pos + (int)turn_ids.size() + 32 >= max_seq) {
                cur_pos = 0; recent_tokens.clear();
                turn_str = "<|im_start|>system\nYou are a concise AI assistant.<|im_end|>\n"
                           "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
                turn_ids = bpe.encode(turn_str, m);
                printf("[Context auto-reset: reached %d tokens]\n", max_seq);
            }
            bool use_samp = (temp > 1e-5f || repeat_penalty > 1.0001f);
            printf("[Response] "); fflush(stdout);
            auto t_p0 = std::chrono::high_resolution_clock::now();
            int next_id = 0;
            for (size_t i = 0; i < turn_ids.size(); ++i) {
                if (cur_pos >= max_seq - 1) break;
                bool is_last = (i + 1 == turn_ids.size());
                next_id = forward_1submit(turn_ids[i], cur_pos++, is_last, is_last && use_samp);
            }
            if (use_samp && !turn_ids.empty()) next_id = sample_top256(temp, top_p, repeat_penalty);
            double prefill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_p0).count();

            int gen_count = 0;
            auto t_g0 = std::chrono::high_resolution_clock::now();
            for (int step = 0; step < max_tokens; ++step) {
                if (next_id == m.eos_token_id || cur_pos >= max_seq - 1) break;
                printf("%s", bpe.decode_token(next_id, m).c_str()); fflush(stdout);
                recent_tokens.push_back(next_id);
                if (recent_tokens.size() > 64) recent_tokens.erase(recent_tokens.begin());
                gen_count++;
                next_id = forward_1submit(next_id, cur_pos++, true, use_samp);
                if (use_samp) next_id = sample_top256(temp, top_p, repeat_penalty);
            }
            double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_g0).count();
            printf("\n[Stats] GPU: %s (Metal 1-Submit GPU-Resident) | Dense E8 %.3f bpw (FWHT-%u) | Prefill: %zu tok (%.1f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) | Ctx: %d/%d | Non-Finite: %d\n",
                   mtl.gpu_name.c_str(), bpw, fw, turn_ids.size(), turn_ids.size() / std::max(prefill_s, 1e-6),
                   gen_count, gen_s, gen_count / std::max(gen_s, 1e-6), cur_pos, max_seq, nf);
        };

        if (interactive) {
            printf("\n=== Interactive Multi-Turn Apple Metal GPU KV-Cache Chat (type /reset to clear context, /exit to quit) ===\n");
            std::string line;
            while (true) {
                printf("\n[You] "); fflush(stdout);
                if (!std::getline(std::cin, line)) break;
                if (line == "/exit" || line == "/quit" || line == "exit" || line == "quit") break;
                if (line == "/reset" || line == "/clear") {
                    cur_pos = 0;
                    printf("[Context cleared: Metal GPU KV-cache reset to 0/%d]\n", max_seq);
                    continue;
                }
                if (line.empty()) continue;
                run_turn(line);
            }
        } else {
            printf("\n[Prompt] %s\n", prompt.c_str());
            run_turn(prompt);
        }
        if (mmap_base) munmap(mmap_base, mmap_len);
    }
    return 0;
}
