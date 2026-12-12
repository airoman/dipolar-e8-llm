/*
 * Dipolar E8 LLM v1.1.0 — Native Apple Silicon Metal End-to-End Dense E8 + FWHT-64 Chat Engine
 *
 * Zero Vulkan / Zero MoltenVK required! Loads a real Q8_0 / F32 Qwen2 / Llama GGUF model directly
 * from local Ollama blobs on macOS (Mac Mini / MacBook Air / Mac Studio M1–M4), packs all
 * Transformer layers into true physical Unified-Memory Dense E8 + FWHT-64 superblocks
 * (4.625 / 3.625 / 2.625 bpw, 0 B LUT, 0 NaN), and executes Q/K/V and Gate/Up projections in
 * batched zero-copy MTLResourceStorageModeShared command buffers via shaders/dipolar_e8_dense_gemv.metal.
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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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

struct MetalE8Matrix {
    uint32_t M = 0, K = 0, bits = 4, fwht_block = 64;
    uint64_t sign_mask = DIPOLAR_FWHT64_SIGN_MASK;
    id<MTLBuffer> data = nil, meta = nil, coset = nil;
};

struct MetalEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> xBuf = nil, y0Buf = nil, y1Buf = nil, y2Buf = nil;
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
        id<MTLFunction> fn = [lib newFunctionWithName:@"dipolar_e8_dense_gemv_metal"];
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        queue = [dev newCommandQueue];
        xBuf  = [dev newBufferWithLength:8192 * 4  options:MTLResourceStorageModeShared];
        y0Buf = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared];
        y1Buf = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared];
        y2Buf = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared];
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

    void prep_x(const float* x, uint32_t K, uint32_t fwht_block, uint64_t sign_mask) {
        float* dst = (float*)xBuf.contents;
        memcpy(dst, x, (size_t)K * 4);
        if (fwht_block > 0u) fwht_vec_forward(dst, K, fwht_block, sign_mask);
    }

    void encode_gemv(id<MTLComputeCommandEncoder> enc, const MetalE8Matrix& m, id<MTLBuffer> outBuf) {
        DenseE8Params p{m.M, m.K, m.bits, 1e-6f};
        [enc setComputePipelineState:pso];
        [enc setBuffer:m.data offset:0 atIndex:0];
        [enc setBuffer:m.meta offset:0 atIndex:1];
        [enc setBuffer:m.coset offset:0 atIndex:2];
        [enc setBuffer:xBuf offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m.M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void gemv1(const MetalE8Matrix& m, const float* x, float* y) {
        @autoreleasepool {
            prep_x(x, m.K, m.fwht_block, m.sign_mask);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemv(enc, m, y0Buf);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            memcpy(y, y0Buf.contents, (size_t)m.M * 4);
        }
    }

    void gemv2(const MetalE8Matrix& m0, const MetalE8Matrix& m1, const float* x, float* y0, float* y1) {
        @autoreleasepool {
            prep_x(x, m0.K, m0.fwht_block, m0.sign_mask);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemv(enc, m0, y0Buf);
            encode_gemv(enc, m1, y1Buf);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            memcpy(y0, y0Buf.contents, (size_t)m0.M * 4);
            memcpy(y1, y1Buf.contents, (size_t)m1.M * 4);
        }
    }

    void gemv3(const MetalE8Matrix& m0, const MetalE8Matrix& m1, const MetalE8Matrix& m2,
               const float* x, float* y0, float* y1, float* y2) {
        @autoreleasepool {
            prep_x(x, m0.K, m0.fwht_block, m0.sign_mask);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemv(enc, m0, y0Buf);
            encode_gemv(enc, m1, y1Buf);
            encode_gemv(enc, m2, y2Buf);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            memcpy(y0, y0Buf.contents, (size_t)m0.M * 4);
            memcpy(y1, y1Buf.contents, (size_t)m1.M * 4);
            memcpy(y2, y2Buf.contents, (size_t)m2.M * 4);
        }
    }
};

struct LayerWeights {
    std::vector<float> attn_norm, ffn_norm, q_bias, k_bias, v_bias;
    MetalE8Matrix wq, wk, wv, wo, wgate, wup, wdown;
};

static inline void dipolar_rmsnorm(const float* x, const float* w, float* y, int D, float eps) {
    float ss = 0.0f; for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float ms = ss / (float)D, inv_rms = sqrtf(ms) / (ms + eps * eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv_rms * w[i];
}

static inline void apply_rope_neox(float* v, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = v + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float ang = (float)pos / powf(theta, (float)(2 * i) / (float)head_dim);
            float c = cosf(ang), s = sinf(ang), x0 = vh[i], x1 = vh[i + half];
            vh[i] = x0 * c - x1 * s; vh[i + half] = x0 * s + x1 * c;
        }
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string gguf_path, metal_path = "shaders/dipolar_e8_dense_gemv.metal";
        std::string prompt = "Explain in two clear sentences how Apple Silicon unified memory runs local LLMs.";
        int bits = 4, fwht_block = 64, max_tokens = 64;
        bool run_selftest = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--selftest") run_selftest = true;
            else if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
            else if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
            else if (a == "--bits" && i + 1 < argc) bits = atoi(argv[++i]);
            else if (a == "--fwht" && i + 1 < argc) fwht_block = atoi(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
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
            printf("[Metal Selftest] PASS: Live Apple Metal GPU GEMV matches CPU FP32 reference!\n");
            return 0;
        }
        GGUFModel m;
        if (!m.load_header(gguf_path)) { fprintf(stderr, "Failed to load GGUF: %s\n", gguf_path.c_str()); return 1; }
        uint32_t ubits = (bits == 2) ? 2u : ((bits == 3) ? 3u : 4u);
        float bpw = (ubits == 4) ? 4.625f : ((ubits == 3) ? 3.625f : 2.625f);
        uint32_t fw = (fwht_block == 64 || fwht_block == 8) ? (uint32_t)fwht_block : 0u;
        uint64_t sm = (fw > 0u) ? DIPOLAR_FWHT64_SIGN_MASK : 0ULL;

        MetalEngine mtl; mtl.init(metal_path);
        printf("[Metal] Apple Silicon GPU: %s | Dense E8 %u-bit (%.3f bpw, FWHT-%u, 0 B LUT)\n",
               mtl.gpu_name.c_str(), ubits, bpw, fw);

        ByteBPE bpe;
        auto tok_embd = m.load_tensor_fp32("token_embd.weight");
        auto out_norm = m.load_tensor_fp32("output_norm.weight");
        int D = m.dim, H = m.hidden_dim, hd = D / m.n_heads, kv_dim = m.n_kv_heads * hd, kv_mul = m.n_heads / m.n_kv_heads;

        std::vector<LayerWeights> lw(m.n_layers);
        auto t_pack0 = std::chrono::high_resolution_clock::now();
        for (int l = 0; l < m.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            lw[l].attn_norm = m.load_tensor_fp32(p + "attn_norm.weight");
            lw[l].ffn_norm  = m.load_tensor_fp32(p + "ffn_norm.weight");
            if (m.tensors.count(p + "attn_q.bias")) lw[l].q_bias = m.load_tensor_fp32(p + "attn_q.bias");
            if (m.tensors.count(p + "attn_k.bias")) lw[l].k_bias = m.load_tensor_fp32(p + "attn_k.bias");
            if (m.tensors.count(p + "attn_v.bias")) lw[l].v_bias = m.load_tensor_fp32(p + "attn_v.bias");
            lw[l].wq    = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "attn_q.weight").data(), D, D, ubits, fw, sm));
            lw[l].wk    = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "attn_k.weight").data(), kv_dim, D, ubits, fw, sm));
            lw[l].wv    = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "attn_v.weight").data(), kv_dim, D, ubits, fw, sm));
            lw[l].wo    = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "attn_output.weight").data(), D, D, ubits, fw, sm));
            lw[l].wgate = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "ffn_gate.weight").data(), H, D, ubits, fw, sm));
            lw[l].wup   = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "ffn_up.weight").data(), H, D, ubits, fw, sm));
            lw[l].wdown = mtl.upload(pack_dense_e8(m.load_tensor_fp32(p + "ffn_down.weight").data(), D, H, ubits, fw, sm));
        }
        double pack_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_pack0).count();
        printf("[Unified RAM] All %d layers packed in %.2fs | Active Weight Memory: %.2f MB (0 B LUT)\n",
               m.n_layers, pack_s, (double)mtl.total_vram_bytes / (1024.0 * 1024.0));

        std::string chat_str =
            "<|im_start|>system\nYou are a concise AI assistant.<|im_end|>\n"
            "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        auto prompt_ids = bpe.encode(chat_str, m);
        int max_seq = (int)prompt_ids.size() + max_tokens + 16;
        std::vector<float> x(D), xb(D), q(D), k(kv_dim), v(kv_dim), att_out(D), hb(H), hb2(H), logits(m.vocab_size);
        std::vector<float> k_cache((size_t)m.n_layers * max_seq * kv_dim, 0.0f);
        std::vector<float> v_cache((size_t)m.n_layers * max_seq * kv_dim, 0.0f);
        int nf = 0;

        auto forward = [&](int tok_id, int pos) {
            memcpy(x.data(), tok_embd.data() + (size_t)tok_id * D, (size_t)D * 4);
            for (int l = 0; l < m.n_layers; ++l) {
                const auto& L = lw[l];
                dipolar_rmsnorm(x.data(), L.attn_norm.data(), xb.data(), D, m.rms_eps);
                mtl.gemv3(L.wq, L.wk, L.wv, xb.data(), q.data(), k.data(), v.data());
                if (!L.q_bias.empty()) for (int i = 0; i < D; ++i) q[i] += L.q_bias[i];
                if (!L.k_bias.empty()) for (int i = 0; i < kv_dim; ++i) k[i] += L.k_bias[i];
                if (!L.v_bias.empty()) for (int i = 0; i < kv_dim; ++i) v[i] += L.v_bias[i];
                apply_rope_neox(q.data(), m.n_heads, hd, pos, m.rope_theta);
                apply_rope_neox(k.data(), m.n_kv_heads, hd, pos, m.rope_theta);
                size_t loff = (size_t)l * max_seq * kv_dim;
                memcpy(k_cache.data() + loff + (size_t)pos * kv_dim, k.data(), (size_t)kv_dim * 4);
                memcpy(v_cache.data() + loff + (size_t)pos * kv_dim, v.data(), (size_t)kv_dim * 4);

                std::vector<float> att(pos + 1);
                float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
                for (int h = 0; h < m.n_heads; ++h) {
                    const float* qh = q.data() + h * hd; int kvh = h / kv_mul; float max_s = -1e30f;
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = k_cache.data() + loff + (size_t)t * kv_dim + kvh * hd;
                        float s = 0.0f; for (int i = 0; i < hd; ++i) s += qh[i] * kh[i];
                        s *= inv_sqrt_hd; att[t] = s; if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f; for (int t = 0; t <= pos; ++t) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
                    float inv_sum = 1.0f / sum_e; float* oh = att_out.data() + h * hd; memset(oh, 0, (size_t)hd * 4);
                    for (int t = 0; t <= pos; ++t) {
                        float w = att[t] * inv_sum; const float* vh = v_cache.data() + loff + (size_t)t * kv_dim + kvh * hd;
                        for (int i = 0; i < hd; ++i) oh[i] += w * vh[i];
                    }
                }
                mtl.gemv1(L.wo, att_out.data(), xb.data());
                for (int i = 0; i < D; ++i) x[i] += xb[i];
                dipolar_rmsnorm(x.data(), L.ffn_norm.data(), xb.data(), D, m.rms_eps);
                mtl.gemv2(L.wgate, L.wup, xb.data(), hb.data(), hb2.data());
                for (int i = 0; i < H; ++i) { float g = hb[i]; hb[i] = (g / (1.0f + expf(-g))) * hb2[i]; }
                mtl.gemv1(L.wdown, hb.data(), xb.data());
                for (int i = 0; i < D; ++i) { x[i] += xb[i]; if (!std::isfinite(x[i])) nf++; }
            }
            dipolar_rmsnorm(x.data(), out_norm.data(), xb.data(), D, m.rms_eps);
            for (int r = 0; r < m.vocab_size; ++r) {
                const float* wr = tok_embd.data() + (size_t)r * D; float acc = 0.0f;
                for (int j = 0; j < D; ++j) acc += wr[j] * xb[j];
                logits[r] = acc;
            }
        };

        printf("\n[Prompt] %s\n[Response] ", prompt.c_str()); fflush(stdout);
        auto t_p0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) forward(prompt_ids[i], (int)i);
        double prefill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_p0).count();

        int pos = (int)prompt_ids.size(), gen_count = 0;
        auto t_g0 = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            int next_id = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (next_id == m.eos_token_id) break;
            printf("%s", bpe.decode_token(next_id, m).c_str()); fflush(stdout);
            gen_count++;
            forward(next_id, pos++);
        }
        double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_g0).count();
        printf("\n\n[Stats] GPU: %s (Metal) | Dense E8 %.3f bpw (FWHT-%u) | Prefill: %zu tok (%.1f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) | Non-Finite: %d\n",
               mtl.gpu_name.c_str(), bpw, fw, prompt_ids.size(), prompt_ids.size() / std::max(prefill_s, 1e-6),
               gen_count, gen_s, gen_count / std::max(gen_s, 1e-6), nf);
    }
    return 0;
}
