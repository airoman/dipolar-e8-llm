#pragma once
/*
 * Dipolar E8 LLM v1.2.0 — Scenario B: 100% GPU-Resident Single-CommandBuffer Vulkan 1.1+ Engine
 *
 * Shared across Windows, Linux, Android Termux, and the native Android Chat APK (JNI).
 * Eliminates all 168 per-layer CPU<->GPU syncs per token:
 *   - 1 single vkQueueSubmit + 1 vkWaitForFences per generated token
 *   - 100% DEVICE_LOCAL weights (all layers + Dense E8 LM-head), activations, and KV-cache
 *   - Fused GPU Dipolar RMSNorm (0 NaN), FWHT-64 RHT, NeoX RoPE, Online Streaming GQA Attention,
 *     SwiGLU, Residual Add, and GPU Argmax -> returns ONLY 8 bytes (next_token_id, nan_count)!
 */
#include <vulkan/vulkan.h>
#include "dipolar_e8_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace dipolar {

#define DIPOLAR_VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "[DipolarVK] Error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); return false; } } while(0)

static constexpr uint64_t FWHT64_SIGN_MASK = 0x96A5C35A695A3CA5ULL;

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; f = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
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

static inline void fwht64_forward(float* v, uint64_t sign_mask) {
    if (sign_mask != 0ULL)
        for (uint32_t i = 0u; i < 64u; ++i)
            if ((sign_mask >> i) & 1ULL) v[i] = -v[i];
    for (uint32_t h = 1u; h < 64u; h <<= 1u)
        for (uint32_t i = 0u; i < 64u; i += (h << 1u))
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b; v[j + h] = a - b;
            }
    for (uint32_t i = 0u; i < 64u; ++i) v[i] *= 0.125f;
}

static inline void snap_e8_8d(const float* w, float inv_s, int qmin, int qmax, float offset, int* qout, float* err2_out) {
    float y[8]; int q[8]; int sum = 0;
    for (int i = 0; i < 8; ++i) {
        y[i] = w[i] * inv_s - offset;
        int qi = std::clamp((int)std::lrint(y[i]), qmin, qmax);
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

struct PackedE8 {
    uint32_t M = 0, K = 0, bits = 4;
    std::vector<uint32_t> data, meta, coset;
};

static inline PackedE8 pack_dense_e8(const float* W, uint32_t M, uint32_t K, uint32_t bits, bool use_fwht64) {
    PackedE8 pm; pm.M = M; pm.K = K; pm.bits = bits;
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
            if (use_fwht64) {
                memcpy(sb_buf, sb_src, 64u * sizeof(float));
                fwht64_forward(sb_buf, FWHT64_SIGN_MASK);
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

struct GGUFTensorInfo { std::string name; std::vector<uint64_t> dims; uint32_t type = 0; uint64_t offset = 0; };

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
            uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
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
        if (it == tensors.end()) return {};
        const auto& ti = it->second;
        uint64_t n_elem = 1; for (auto d : ti.dims) n_elem *= d;
        std::vector<float> out((size_t)n_elem);
        std::ifstream f(path, std::ios::binary); f.seekg((std::streamoff)(data_start + ti.offset));
        if (ti.type == 0) {
            f.read((char*)out.data(), (std::streamsize)(n_elem * 4));
        } else if (ti.type == 8) {
            uint64_t nb = n_elem / 32;
            std::vector<uint8_t> raw((size_t)(nb * 34));
            f.read((char*)raw.data(), (std::streamsize)raw.size());
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = raw.data() + b * 34;
                uint16_t dh; memcpy(&dh, bp, 2); float d = fp16_to_fp32(dh);
                const int8_t* qs = (const int8_t*)(bp + 2);
                float* dst = out.data() + b * 32;
                for (int i = 0; i < 32; ++i) dst[i] = d * (float)qs[i];
            }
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

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct OpsPush {
    uint32_t op, p0, p1, p2, p3;
    float    f0;
    uint32_t sign_lo, sign_hi;
};

struct GpuResidentEngine {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_gemv = VK_NULL_HANDLE, dsl_ops = VK_NULL_HANDLE;
    VkPipelineLayout pl_gemv = VK_NULL_HANDLE, pl_ops = VK_NULL_HANDLE;
    VkPipeline pipe_gemv = VK_NULL_HANDLE, pipe_ops = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;

    std::string gpu_name;
    GGUFModel model;
    ByteBPE bpe;
    std::vector<uint16_t> tok_embd_fp16; // v1.3.0: FP16 host embeddings (2x lower host RSS!)
    uint32_t bits = 4, fwht_block = 64, max_seq = 4096;
    uint64_t rng_state = 0xD1A01A5E81234567ULL;
    size_t total_vram_bytes = 0;
    std::vector<VkBuf> owned_bufs;

    // GPU-resident activation & KV-cache buffers
    VkBuf d_dummy, d_x_host, d_x, d_xb, d_q, d_k, d_v, d_att, d_hb, d_hb2, d_logits, d_kcache, d_vcache, d_out_u32;

    struct LayerGpu {
        VkBuf attn_norm, ffn_norm, qkv_bias;
        bool has_qkv_bias = false;
        VkDescriptorSet ds_wq, ds_wk, ds_wv, ds_wo, ds_wgate, ds_wup, ds_wdown;
        VkDescriptorSet ds_norm1, ds_rope_kv, ds_attn, ds_fwht_att, ds_res_norm2, ds_swiglu, ds_res2;
    };
    std::vector<LayerGpu> layers;
    VkBuf d_out_norm;
    VkDescriptorSet ds_out_norm, ds_lm_head, ds_argmax;

    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags props) {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) return i;
        return 0;
    }

    VkBuf create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool map_it = false) {
        VkBuf b; b.size = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = b.size; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(dev, &ci, nullptr, &b.buf);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
        vkAllocateMemory(dev, &ai, nullptr, &b.mem);
        vkBindBufferMemory(dev, b.buf, b.mem, 0);
        if (map_it) vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped);
        owned_bufs.push_back(b);
        return b;
    }

    void upload_device(VkBuf& dst, const void* src, size_t bytes) {
        VkBuf stg; stg.size = std::max<VkDeviceSize>(bytes, 16);
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = stg.size; ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(dev, &ci, nullptr, &stg.buf);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, stg.buf, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(dev, &ai, nullptr, &stg.mem);
        vkBindBufferMemory(dev, stg.buf, stg.mem, 0);
        vkMapMemory(dev, stg.mem, 0, bytes, 0, &stg.mapped);
        memcpy(stg.mapped, src, bytes);
        vkUnmapMemory(dev, stg.mem);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyBuffer(dev, stg.buf, nullptr);
        vkFreeMemory(dev, stg.mem, nullptr);
    }

    VkBuf make_device_floats(const std::vector<float>& v) {
        size_t sz = std::max<size_t>(v.size() * 4, 16);
        VkBuf b = create_buf(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!v.empty()) upload_device(b, v.data(), v.size() * 4);
        total_vram_bytes += sz;
        return b;
    }

    VkDescriptorSet alloc_gemv_ds(const PackedE8& pm, VkBuffer x_b, VkBuffer y_b) {
        size_t bd = pm.data.size() * 4, bm = pm.meta.size() * 4, bc = pm.coset.size() * 4;
        VkBuf bdata = create_buf(bd, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf bmeta = create_buf(bm, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf bcos  = create_buf(bc, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        upload_device(bdata, pm.data.data(), bd);
        upload_device(bmeta, pm.meta.data(), bm);
        upload_device(bcos, pm.coset.data(), bc);
        total_vram_bytes += bd + bm + bc;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl_gemv;
        vkAllocateDescriptorSets(dev, &dsai, &ds);
        VkDescriptorBufferInfo dbis[6] = {
            {d_dummy.buf, 0, VK_WHOLE_SIZE}, {bdata.buf, 0, VK_WHOLE_SIZE},
            {bmeta.buf, 0, VK_WHOLE_SIZE},   {bcos.buf, 0, VK_WHOLE_SIZE},
            {x_b, 0, VK_WHOLE_SIZE},         {y_b, 0, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet ws[6]{};
        for (uint32_t i = 0; i < 6; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);
        return ds;
    }

    VkDescriptorSet alloc_ops_ds(VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3, VkBuffer b4, VkBuffer b5) {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl_ops;
        vkAllocateDescriptorSets(dev, &dsai, &ds);
        VkDescriptorBufferInfo dbis[7] = {
            {b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE}, {b2, 0, VK_WHOLE_SIZE},
            {b3, 0, VK_WHOLE_SIZE}, {b4, 0, VK_WHOLE_SIZE}, {b5, 0, VK_WHOLE_SIZE},
            {d_out_u32.buf, 0, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet ws[7]{};
        for (uint32_t i = 0; i < 7; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(dev, 7, ws, 0, nullptr);
        return ds;
    }

    bool loaded_from_cache = false;

    bool init(int gpu_idx, const std::vector<uint32_t>& gemv_spv, const std::vector<uint32_t>& ops_spv,
              const std::string& gguf_path, uint32_t qbits = 4, uint32_t fwht = 64, uint32_t max_ctx = 4096,
              bool use_cache = true) {
        bits = qbits; fwht_block = fwht; max_seq = max_ctx;
        std::error_code fs_ec;
        uint64_t gguf_size = std::filesystem::file_size(gguf_path, fs_ec);
        if (fs_ec) gguf_size = 0ull;
        std::string cache_path = dipolar_cache::default_cache_path(gguf_path, bits, fwht);

        bool has_valid_cache = false;
        dipolar_cache::E8BinHeader chdr{};
        std::vector<dipolar_cache::E8BinEntry> cents;
        if (use_cache) {
            std::ifstream cf(cache_path, std::ios::binary);
            if (cf && cf.read((char*)&chdr, sizeof(chdr)) &&
                chdr.magic == dipolar_cache::E8BIN_MAGIC &&
                chdr.version == dipolar_cache::E8BIN_VERSION &&
                chdr.bits == bits && chdr.fwht_block == fwht &&
                (gguf_size == 0ull || chdr.source_gguf_size == gguf_size)) {
                cents.resize(chdr.entry_count);
                if (cf.read((char*)cents.data(), (std::streamsize)(cents.size() * sizeof(dipolar_cache::E8BinEntry)))) {
                    model.n_layers = (int)chdr.n_layers; model.dim = (int)chdr.dim; model.hidden_dim = (int)chdr.hidden_dim;
                    model.n_heads = (int)chdr.n_heads; model.n_kv_heads = (int)chdr.n_kv_heads;
                    model.vocab_size = (int)chdr.vocab_size; model.eos_token_id = chdr.eos_token_id;
                    model.arch = (chdr.is_neox != 0u) ? "qwen2" : "llama";
                    model.rope_theta = chdr.rope_theta; model.rms_eps = chdr.rms_eps;
                    has_valid_cache = true;
                }
            }
        }
        if (!has_valid_cache) {
            if (!model.load_header(gguf_path)) { fprintf(stderr, "Cannot load GGUF: %s\n", gguf_path.c_str()); return false; }
        }

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "DipolarE8Resident"; app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        DIPOLAR_VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t gcnt = 0; vkEnumeratePhysicalDevices(inst, &gcnt, nullptr);
        if (gcnt == 0) return false;
        std::vector<VkPhysicalDevice> gpus(gcnt); vkEnumeratePhysicalDevices(inst, &gcnt, gpus.data());
        if (gpu_idx < 0 || gpu_idx >= (int)gcnt) gpu_idx = 0;
        phys = gpus[gpu_idx];
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
        gpu_name = props.deviceName;

        uint32_t qcnt = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qps.data());
        for (uint32_t i = 0; i < qcnt; ++i) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        DIPOLAR_VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        DIPOLAR_VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        DIPOLAR_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        DIPOLAR_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

        auto make_pipe = [&](uint32_t n_binds, uint32_t pc_sz, const std::vector<uint32_t>& code,
                             VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe) -> bool {
            std::vector<VkDescriptorSetLayoutBinding> bs(n_binds);
            for (uint32_t i = 0; i < n_binds; ++i) {
                bs[i].binding = i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bs[i].descriptorCount = 1; bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dslci.bindingCount = n_binds; dslci.pBindings = bs.data();
            DIPOLAR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
            DIPOLAR_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = code.size() * 4; smci.pCode = code.data();
            VkShaderModule sm; DIPOLAR_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
            cpci.layout = pl;
            DIPOLAR_VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
            vkDestroyShaderModule(dev, sm, nullptr);
            return true;
        };
        if (!make_pipe(6, 16, gemv_spv, dsl_gemv, pl_gemv, pipe_gemv)) return false;
        if (!make_pipe(7, sizeof(OpsPush), ops_spv, dsl_ops, pl_ops, pipe_ops)) return false;

        uint32_t max_sets = (uint32_t)(model.n_layers * 16 + 32);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 7};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = max_sets; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        DIPOLAR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

        int D = model.dim, H = model.hidden_dim, hd = D / model.n_heads, kv_dim = model.n_kv_heads * hd;
        d_dummy   = create_buf(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_x_host  = create_buf((size_t)D * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        d_x       = create_buf((size_t)D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_xb      = create_buf((size_t)D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_q       = create_buf((size_t)D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_k       = create_buf((size_t)kv_dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_v       = create_buf((size_t)kv_dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_att     = create_buf((size_t)D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_hb      = create_buf((size_t)H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_hb2     = create_buf((size_t)H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_logits  = create_buf((size_t)model.vocab_size * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        size_t kv_bytes = (size_t)model.n_layers * max_seq * kv_dim * 2; // v1.3.0: FP16 KV-cache (2x smaller!)
        d_kcache  = create_buf(kv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_vcache  = create_buf(kv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d_out_u32 = create_buf(520 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        memset(d_out_u32.mapped, 0, 520 * 4);

        auto alloc_gemv_raw = [&](const uint32_t* d_ptr, size_t bd, const uint32_t* m_ptr, size_t bm,
                                  const uint32_t* c_ptr, size_t bc, VkBuffer x_b, VkBuffer y_b) -> VkDescriptorSet {
            VkBuf bdata = create_buf(bd, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkBuf bmeta = create_buf(bm, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkBuf bcos  = create_buf(bc, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            upload_device(bdata, d_ptr, bd);
            upload_device(bmeta, m_ptr, bm);
            upload_device(bcos, c_ptr, bc);
            total_vram_bytes += bd + bm + bc;
            VkDescriptorSet ds = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl_gemv;
            vkAllocateDescriptorSets(dev, &dsai, &ds);
            VkDescriptorBufferInfo dbis[6] = {
                {d_dummy.buf, 0, VK_WHOLE_SIZE}, {bdata.buf, 0, VK_WHOLE_SIZE},
                {bmeta.buf, 0, VK_WHOLE_SIZE},   {bcos.buf, 0, VK_WHOLE_SIZE},
                {x_b, 0, VK_WHOLE_SIZE},         {y_b, 0, VK_WHOLE_SIZE}
            };
            VkWriteDescriptorSet ws[6]{};
            for (uint32_t i = 0; i < 6; ++i) {
                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
                ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
            }
            vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);
            return ds;
        };

        bool use_fw = (fwht_block == 64u);
        layers.resize(model.n_layers);

        if (has_valid_cache) {
            loaded_from_cache = true;
            std::ifstream cf(cache_path, std::ios::binary);
            auto read_blob = [&](const dipolar_cache::E8BinEntry& e, std::vector<uint8_t>& buf) {
                buf.resize((size_t)e.nbytes);
                if (e.nbytes > 0) { cf.seekg((std::streamoff)e.offset); cf.read((char*)buf.data(), (std::streamsize)e.nbytes); }
            };
            struct Triple { std::vector<uint8_t> d, m, c; };
            Triple lm_t;
            std::vector<Triple> wq_t(model.n_layers), wk_t(model.n_layers), wv_t(model.n_layers),
                                wo_t(model.n_layers), wg_t(model.n_layers), wu_t(model.n_layers), wd_t(model.n_layers);
            std::vector<uint8_t> tmp;
            for (const auto& e : cents) {
                if (e.kind == dipolar_cache::TK_VOCAB_BLOB) {
                    read_blob(e, tmp);
                    std::vector<std::pair<std::string, int>> merges;
                    dipolar_cache::decode_vocab_blob(tmp.data(), tmp.size(), model.vocab, merges);
                    for (size_t vi = 0; vi < model.vocab.size(); ++vi) model.token_to_id[model.vocab[vi]] = (int)vi;
                    model.merge_rank.reserve(merges.size());
                    for (const auto& kv : merges) model.merge_rank[kv.first] = kv.second;
                } else if (e.kind == dipolar_cache::TK_TOK_EMBD_F16) {
                    tok_embd_fp16.resize((size_t)(e.nbytes / 2));
                    cf.seekg((std::streamoff)e.offset);
                    cf.read((char*)tok_embd_fp16.data(), (std::streamsize)e.nbytes);
                } else if (e.kind == dipolar_cache::TK_OUT_NORM_F32) {
                    std::vector<float> v((size_t)(e.nbytes / 4));
                    cf.seekg((std::streamoff)e.offset); cf.read((char*)v.data(), (std::streamsize)e.nbytes);
                    d_out_norm = make_device_floats(v);
                } else if (e.kind == dipolar_cache::TK_LM_DATA) read_blob(e, lm_t.d);
                else if (e.kind == dipolar_cache::TK_LM_META) read_blob(e, lm_t.m);
                else if (e.kind == dipolar_cache::TK_LM_COSET) read_blob(e, lm_t.c);
                else if (e.layer >= 0 && e.layer < model.n_layers) {
                    int li = e.layer;
                    auto& L = layers[li];
                    if (e.kind == dipolar_cache::TK_ATTN_NORM || e.kind == dipolar_cache::TK_FFN_NORM || e.kind == dipolar_cache::TK_QKV_BIAS) {
                        std::vector<float> v((size_t)(e.nbytes / 4));
                        cf.seekg((std::streamoff)e.offset); cf.read((char*)v.data(), (std::streamsize)e.nbytes);
                        if (e.kind == dipolar_cache::TK_ATTN_NORM) L.attn_norm = make_device_floats(v);
                        else if (e.kind == dipolar_cache::TK_FFN_NORM) L.ffn_norm = make_device_floats(v);
                        else { L.qkv_bias = make_device_floats(v); L.has_qkv_bias = true; }
                    } else if (e.kind <= dipolar_cache::TK_WQ_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WQ_DATA); read_blob(e, s==0?wq_t[li].d:(s==1?wq_t[li].m:wq_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WK_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WK_DATA); read_blob(e, s==0?wk_t[li].d:(s==1?wk_t[li].m:wk_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WV_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WV_DATA); read_blob(e, s==0?wv_t[li].d:(s==1?wv_t[li].m:wv_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WO_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WO_DATA); read_blob(e, s==0?wo_t[li].d:(s==1?wo_t[li].m:wo_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WG_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WG_DATA); read_blob(e, s==0?wg_t[li].d:(s==1?wg_t[li].m:wg_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WU_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WU_DATA); read_blob(e, s==0?wu_t[li].d:(s==1?wu_t[li].m:wu_t[li].c));
                    } else if (e.kind <= dipolar_cache::TK_WD_COSET) {
                        int s = (int)(e.kind - dipolar_cache::TK_WD_DATA); read_blob(e, s==0?wd_t[li].d:(s==1?wd_t[li].m:wd_t[li].c));
                    }
                }
            }
            ds_lm_head = alloc_gemv_raw((const uint32_t*)lm_t.d.data(), lm_t.d.size(),
                                        (const uint32_t*)lm_t.m.data(), lm_t.m.size(),
                                        (const uint32_t*)lm_t.c.data(), lm_t.c.size(), d_xb.buf, d_logits.buf);
            ds_out_norm = alloc_ops_ds(d_x.buf, d_out_norm.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            ds_argmax   = alloc_ops_ds(d_logits.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            for (int l = 0; l < model.n_layers; ++l) {
                auto& L = layers[l];
                if (!L.has_qkv_bias) L.qkv_bias = d_dummy;
                L.ds_wq    = alloc_gemv_raw((const uint32_t*)wq_t[l].d.data(), wq_t[l].d.size(), (const uint32_t*)wq_t[l].m.data(), wq_t[l].m.size(), (const uint32_t*)wq_t[l].c.data(), wq_t[l].c.size(), d_xb.buf, d_q.buf);
                L.ds_wk    = alloc_gemv_raw((const uint32_t*)wk_t[l].d.data(), wk_t[l].d.size(), (const uint32_t*)wk_t[l].m.data(), wk_t[l].m.size(), (const uint32_t*)wk_t[l].c.data(), wk_t[l].c.size(), d_xb.buf, d_k.buf);
                L.ds_wv    = alloc_gemv_raw((const uint32_t*)wv_t[l].d.data(), wv_t[l].d.size(), (const uint32_t*)wv_t[l].m.data(), wv_t[l].m.size(), (const uint32_t*)wv_t[l].c.data(), wv_t[l].c.size(), d_xb.buf, d_v.buf);
                L.ds_wo    = alloc_gemv_raw((const uint32_t*)wo_t[l].d.data(), wo_t[l].d.size(), (const uint32_t*)wo_t[l].m.data(), wo_t[l].m.size(), (const uint32_t*)wo_t[l].c.data(), wo_t[l].c.size(), d_att.buf, d_xb.buf);
                L.ds_wgate = alloc_gemv_raw((const uint32_t*)wg_t[l].d.data(), wg_t[l].d.size(), (const uint32_t*)wg_t[l].m.data(), wg_t[l].m.size(), (const uint32_t*)wg_t[l].c.data(), wg_t[l].c.size(), d_xb.buf, d_hb.buf);
                L.ds_wup   = alloc_gemv_raw((const uint32_t*)wu_t[l].d.data(), wu_t[l].d.size(), (const uint32_t*)wu_t[l].m.data(), wu_t[l].m.size(), (const uint32_t*)wu_t[l].c.data(), wu_t[l].c.size(), d_xb.buf, d_hb2.buf);
                L.ds_wdown = alloc_gemv_raw((const uint32_t*)wd_t[l].d.data(), wd_t[l].d.size(), (const uint32_t*)wd_t[l].m.data(), wd_t[l].m.size(), (const uint32_t*)wd_t[l].c.data(), wd_t[l].c.size(), d_hb.buf, d_xb.buf);
                L.ds_norm1     = alloc_ops_ds(d_x.buf, L.attn_norm.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
                L.ds_rope_kv   = alloc_ops_ds(d_q.buf, d_k.buf, d_v.buf, d_kcache.buf, d_vcache.buf, L.qkv_bias.buf);
                L.ds_attn      = alloc_ops_ds(d_q.buf, d_kcache.buf, d_vcache.buf, d_att.buf, d_dummy.buf, d_dummy.buf);
                L.ds_fwht_att  = alloc_ops_ds(d_att.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
                L.ds_res_norm2 = alloc_ops_ds(d_x.buf, L.ffn_norm.buf, d_xb.buf, d_xb.buf, d_dummy.buf, d_dummy.buf);
                L.ds_swiglu    = alloc_ops_ds(d_hb.buf, d_hb2.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
                L.ds_res2      = alloc_ops_ds(d_x.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            }
            return true;
        }

        auto tok_fp32 = model.load_tensor_fp32("token_embd.weight");
        auto out_norm_fp32 = model.load_tensor_fp32("output_norm.weight");
        d_out_norm = make_device_floats(out_norm_fp32);
        PackedE8 plm;
        if (model.tensors.count("output.weight")) {
            auto lm_w = model.load_tensor_fp32("output.weight");
            plm = pack_dense_e8(lm_w.data(), (uint32_t)model.vocab_size, (uint32_t)D, bits, use_fw);
        } else {
            plm = pack_dense_e8(tok_fp32.data(), (uint32_t)model.vocab_size, (uint32_t)D, bits, use_fw);
        }
        ds_lm_head = alloc_gemv_ds(plm, d_xb.buf, d_logits.buf);
        tok_embd_fp16.resize(tok_fp32.size());
        for (size_t i = 0; i < tok_fp32.size(); ++i) tok_embd_fp16[i] = fp32_to_fp16(tok_fp32[i]);
        tok_fp32.clear(); tok_fp32.shrink_to_fit();

        ds_out_norm = alloc_ops_ds(d_x.buf, d_out_norm.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
        ds_argmax   = alloc_ops_ds(d_logits.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);

        struct HeldL { std::vector<float> an, fn, qkv; PackedE8 wq, wk, wv, wo, wg, wu, wd; };
        std::vector<HeldL> held(use_cache ? model.n_layers : 0);

        for (int l = 0; l < model.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& L = layers[l];
            auto an = model.load_tensor_fp32(p + "attn_norm.weight");
            auto fn = model.load_tensor_fp32(p + "ffn_norm.weight");
            L.attn_norm = make_device_floats(an);
            L.ffn_norm  = make_device_floats(fn);
            std::vector<float> qkv;
            if (model.tensors.count(p + "attn_q.bias")) {
                auto qb = model.load_tensor_fp32(p + "attn_q.bias");
                auto kb = model.load_tensor_fp32(p + "attn_k.bias");
                auto vb = model.load_tensor_fp32(p + "attn_v.bias");
                qkv.reserve(D + 2 * kv_dim);
                qkv.insert(qkv.end(), qb.begin(), qb.end());
                qkv.insert(qkv.end(), kb.begin(), kb.end());
                qkv.insert(qkv.end(), vb.begin(), vb.end());
                L.qkv_bias = make_device_floats(qkv);
                L.has_qkv_bias = true;
            } else {
                L.qkv_bias = d_dummy;
                L.has_qkv_bias = false;
            }
            auto pq = pack_dense_e8(model.load_tensor_fp32(p + "attn_q.weight").data(), D, D, bits, use_fw);
            auto pk = pack_dense_e8(model.load_tensor_fp32(p + "attn_k.weight").data(), kv_dim, D, bits, use_fw);
            auto pv = pack_dense_e8(model.load_tensor_fp32(p + "attn_v.weight").data(), kv_dim, D, bits, use_fw);
            auto po = pack_dense_e8(model.load_tensor_fp32(p + "attn_output.weight").data(), D, D, bits, use_fw);
            auto pg = pack_dense_e8(model.load_tensor_fp32(p + "ffn_gate.weight").data(), H, D, bits, use_fw);
            auto pu = pack_dense_e8(model.load_tensor_fp32(p + "ffn_up.weight").data(), H, D, bits, use_fw);
            auto pd = pack_dense_e8(model.load_tensor_fp32(p + "ffn_down.weight").data(), D, H, bits, use_fw);

            L.ds_wq    = alloc_gemv_ds(pq, d_xb.buf, d_q.buf);
            L.ds_wk    = alloc_gemv_ds(pk, d_xb.buf, d_k.buf);
            L.ds_wv    = alloc_gemv_ds(pv, d_xb.buf, d_v.buf);
            L.ds_wo    = alloc_gemv_ds(po, d_att.buf, d_xb.buf);
            L.ds_wgate = alloc_gemv_ds(pg, d_xb.buf, d_hb.buf);
            L.ds_wup   = alloc_gemv_ds(pu, d_xb.buf, d_hb2.buf);
            L.ds_wdown = alloc_gemv_ds(pd, d_hb.buf, d_xb.buf);

            L.ds_norm1     = alloc_ops_ds(d_x.buf, L.attn_norm.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            L.ds_rope_kv   = alloc_ops_ds(d_q.buf, d_k.buf, d_v.buf, d_kcache.buf, d_vcache.buf, L.qkv_bias.buf);
            L.ds_attn      = alloc_ops_ds(d_q.buf, d_kcache.buf, d_vcache.buf, d_att.buf, d_dummy.buf, d_dummy.buf);
            L.ds_fwht_att  = alloc_ops_ds(d_att.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            L.ds_res_norm2 = alloc_ops_ds(d_x.buf, L.ffn_norm.buf, d_xb.buf, d_xb.buf, d_dummy.buf, d_dummy.buf);
            L.ds_swiglu    = alloc_ops_ds(d_hb.buf, d_hb2.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);
            L.ds_res2      = alloc_ops_ds(d_x.buf, d_xb.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf, d_dummy.buf);

            if (use_cache) {
                held[l] = {std::move(an), std::move(fn), std::move(qkv),
                           std::move(pq), std::move(pk), std::move(pv), std::move(po), std::move(pg), std::move(pu), std::move(pd)};
            }
        }

        if (use_cache) {
            std::vector<std::pair<std::string, int>> merges(model.merge_rank.begin(), model.merge_rank.end());
            auto vblob = dipolar_cache::encode_vocab_blob(model.vocab, merges);
            dipolar_cache::E8BinHeader hdr{};
            hdr.bits = bits; hdr.fwht_block = fwht_block;
            hdr.n_layers = (uint32_t)model.n_layers; hdr.dim = (uint32_t)D; hdr.hidden_dim = (uint32_t)H;
            hdr.n_heads = (uint32_t)model.n_heads; hdr.n_kv_heads = (uint32_t)model.n_kv_heads;
            hdr.vocab_size = (uint32_t)model.vocab_size; hdr.eos_token_id = model.eos_token_id;
            hdr.is_neox = (model.arch != "llama") ? 1u : 0u; hdr.rope_theta = model.rope_theta; hdr.rms_eps = model.rms_eps;
            hdr.source_gguf_size = gguf_size;

            std::vector<dipolar_cache::CacheWriteBlob> blobs;
            blobs.push_back({dipolar_cache::TK_VOCAB_BLOB, -1, vblob.data(), vblob.size()});
            blobs.push_back({dipolar_cache::TK_TOK_EMBD_F16, -1, tok_embd_fp16.data(), tok_embd_fp16.size() * 2});
            blobs.push_back({dipolar_cache::TK_OUT_NORM_F32, -1, out_norm_fp32.data(), out_norm_fp32.size() * 4});
            blobs.push_back({dipolar_cache::TK_LM_DATA, -1, plm.data.data(), plm.data.size() * 4});
            blobs.push_back({dipolar_cache::TK_LM_META, -1, plm.meta.data(), plm.meta.size() * 4});
            blobs.push_back({dipolar_cache::TK_LM_COSET, -1, plm.coset.data(), plm.coset.size() * 4});
            auto push_m = [&](int li, uint32_t k0, const PackedE8& pm) {
                blobs.push_back({k0, li, pm.data.data(), pm.data.size() * 4});
                blobs.push_back({k0 + 1u, li, pm.meta.data(), pm.meta.size() * 4});
                blobs.push_back({k0 + 2u, li, pm.coset.data(), pm.coset.size() * 4});
            };
            for (int l = 0; l < model.n_layers; ++l) {
                blobs.push_back({dipolar_cache::TK_ATTN_NORM, l, held[l].an.data(), held[l].an.size() * 4});
                blobs.push_back({dipolar_cache::TK_FFN_NORM, l, held[l].fn.data(), held[l].fn.size() * 4});
                if (!held[l].qkv.empty())
                    blobs.push_back({dipolar_cache::TK_QKV_BIAS, l, held[l].qkv.data(), held[l].qkv.size() * 4});
                push_m(l, dipolar_cache::TK_WQ_DATA, held[l].wq);
                push_m(l, dipolar_cache::TK_WK_DATA, held[l].wk);
                push_m(l, dipolar_cache::TK_WV_DATA, held[l].wv);
                push_m(l, dipolar_cache::TK_WO_DATA, held[l].wo);
                push_m(l, dipolar_cache::TK_WG_DATA, held[l].wg);
                push_m(l, dipolar_cache::TK_WU_DATA, held[l].wu);
                push_m(l, dipolar_cache::TK_WD_DATA, held[l].wd);
            }
            dipolar_cache::write_e8bin(cache_path, hdr, blobs);
        }
        return true;
    }

    inline void barrier_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Executes ALL 24 Transformer layers + Attention + SwiGLU + LM-Head + Argmax/Top-256 in ONE vkQueueSubmit!
    int forward_single_submit(int token_id, uint32_t pos, bool need_argmax, uint32_t& nan_out, bool export_top256 = false) {
        uint32_t D = (uint32_t)model.dim, H = (uint32_t)model.hidden_dim;
        uint32_t hd = D / (uint32_t)model.n_heads, kv_dim = (uint32_t)model.n_kv_heads * hd;
        uint32_t kv_half = kv_dim >> 1u;
        uint32_t slo = (uint32_t)(FWHT64_SIGN_MASK & 0xFFFFFFFFu);
        uint32_t shi = (uint32_t)(FWHT64_SIGN_MASK >> 32u);

        float* xh = (float*)d_x_host.mapped;
        const uint16_t* emb = tok_embd_fp16.data() + (size_t)token_id * D;
        for (uint32_t i = 0; i < D; ++i) xh[i] = fp16_to_fp32(emb[i]);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkBufferCopy cp{0, 0, (VkDeviceSize)D * 4};
        vkCmdCopyBuffer(cmd, d_x_host.buf, d_x.buf, 1, &cp);
        VkMemoryBarrier mb_tr{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb_tr.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb_tr.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb_tr, 0, nullptr, 0, nullptr);

        auto run_gemv = [&](VkDescriptorSet ds, uint32_t M, uint32_t K, uint32_t b) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_gemv, 0, 1, &ds, 0, nullptr);
            uint32_t pc[4] = {M, K, 2u, b};
            vkCmdPushConstants(cmd, pl_gemv, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cmd, (M + 15u) / 16u, 1, 1);
        };
        auto run_ops = [&](VkDescriptorSet ds, const OpsPush& pc, uint32_t gx) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ops);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_ops, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pl_ops, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OpsPush), &pc);
            vkCmdDispatch(cmd, gx, 1, 1);
        };

        for (int l = 0; l < model.n_layers; ++l) {
            const auto& L = layers[l];
            uint32_t layer_kv_base = (uint32_t)l * max_seq * kv_half;

            // 1. Dipolar RMSNorm + FWHT-64 -> d_xb
            run_ops(L.ds_norm1, {0u, D, fwht_block, 0u, 0u, model.rms_eps, slo, shi}, 1u);
            barrier_compute();
            // 2. Q, K, V GEMVs (independent -> run concurrently in same wave!)
            run_gemv(L.ds_wq, D, D, bits);
            run_gemv(L.ds_wk, kv_dim, D, bits);
            run_gemv(L.ds_wv, kv_dim, D, bits);
            barrier_compute();
            // 3. Bias + RoPE (NeoX for Qwen2/Gemma, interleaved for Llama/SmolLM2) + KV-cache store
            bool is_neox = (model.arch != "llama");
            uint32_t rope_flags = (L.has_qkv_bias ? 1u : 0u) | (is_neox ? 2u : 0u);
            run_ops(L.ds_rope_kv, {2u, (uint32_t)model.n_heads, (uint32_t)model.n_kv_heads, hd, pos, model.rope_theta, rope_flags, layer_kv_base}, 1u);
            barrier_compute();
            // 4. Multi-head GQA Causal Attention -> d_att
            run_ops(L.ds_attn, {3u, (uint32_t)model.n_heads, (uint32_t)model.n_kv_heads, hd, pos, 0.0f, 0u, layer_kv_base}, (uint32_t)model.n_heads);
            barrier_compute();
            if (fwht_block == 64u) {
                run_ops(L.ds_fwht_att, {7u, D, 0u, 0u, 0u, 0.0f, slo, shi}, (D + 255u) / 256u);
                barrier_compute();
            }
            // 5. Output projection Wo -> d_xb
            run_gemv(L.ds_wo, D, D, bits);
            barrier_compute();
            // 6. Residual Add (x += xb) + FFN Dipolar RMSNorm + FWHT-64 -> d_xb
            run_ops(L.ds_res_norm2, {1u, D, fwht_block, 0u, 0u, model.rms_eps, slo, shi}, 1u);
            barrier_compute();
            // 7. Gate + Up GEMVs (concurrent!)
            run_gemv(L.ds_wgate, H, D, bits);
            run_gemv(L.ds_wup, H, D, bits);
            barrier_compute();
            // 8. SwiGLU + FWHT-64 -> d_hb
            run_ops(L.ds_swiglu, {4u, H, fwht_block, 0u, 0u, 0.0f, slo, shi}, (H + 255u) / 256u);
            barrier_compute();
            // 9. Down projection -> d_xb + Residual Add (x += xb)
            run_gemv(L.ds_wdown, D, H, bits);
            barrier_compute();
            run_ops(L.ds_res2, {5u, D, 0u, 0u, 0u, 0.0f, 0u, 0u}, (D + 255u) / 256u);
            barrier_compute();
        }

        if (need_argmax) {
            run_ops(ds_out_norm, {0u, D, fwht_block, 0u, 0u, model.rms_eps, slo, shi}, 1u);
            barrier_compute();
            run_gemv(ds_lm_head, (uint32_t)model.vocab_size, D, bits);
            barrier_compute();
            run_ops(ds_argmax, {6u, (uint32_t)model.vocab_size, export_top256 ? 1u : 0u, 0u, 0u, 0.0f, 0u, 0u}, 1u);
        }

        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

        const uint32_t* res = (const uint32_t*)d_out_u32.mapped;
        nan_out = res[1];
        return need_argmax ? (int)res[0] : 0;
    }

    uint32_t cur_pos = 0;
    std::vector<int> recent_tokens;

    void reset_context() { cur_pos = 0; recent_tokens.clear(); }

    int sample_top256(float temp, float top_p, float repeat_penalty) {
        const uint32_t* res = (const uint32_t*)d_out_u32.mapped;
        if (temp <= 1e-5f && repeat_penalty <= 1.0001f) return (int)res[0];
        struct Cand { int id; float val; };
        Cand cs[256];
        for (int i = 0; i < 256; ++i) {
            int tid = (int)res[2 + i];
            float v = 0.0f;
            memcpy(&v, &res[258 + i], 4);
            if (repeat_penalty > 1.0001f) {
                for (int r : recent_tokens) {
                    if (r == tid) { v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty); break; }
                }
            }
            cs[i] = {tid, v};
        }
        std::sort(cs, cs + 256, [](const Cand& a, const Cand& b) { return a.val > b.val; });
        if (temp <= 1e-5f) return cs[0].id;
        float mx = cs[0].val, inv_t = 1.0f / temp, sum = 0.0f;
        float probs[256];
        for (int i = 0; i < 256; ++i) { probs[i] = expf((cs[i].val - mx) * inv_t); sum += probs[i]; }
        float inv_s = 1.0f / std::max(sum, 1e-12f);
        for (int i = 0; i < 256; ++i) probs[i] *= inv_s;
        float cum = 0.0f; int cut = 256;
        for (int i = 0; i < 256; ++i) { cum += probs[i]; if (cum >= top_p) { cut = i + 1; break; } }
        rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
        float r = (float)(rng_state & 0xFFFFFFu) / (float)0x1000000u * cum;
        float acc = 0.0f;
        for (int i = 0; i < cut; ++i) { acc += probs[i]; if (r <= acc) return cs[i].id; }
        return cs[0].id;
    }

    void generate_raw(const std::string& chat_str, int max_tokens, const std::function<void(const std::string&)>& on_token,
                      double& prefill_tps, double& decode_tps, int& prompt_tokens, int& gen_tokens, uint32_t& nan_cnt,
                      bool reset = false, float temp = 0.0f, float top_p = 0.95f, float repeat_penalty = 1.0f) {
        memset(d_out_u32.mapped, 0, 520 * 4);
        if (reset) reset_context();
        auto prompt_ids = bpe.encode(chat_str, model);
        prompt_tokens = (int)prompt_ids.size();
        if (cur_pos > 0 && cur_pos + (uint32_t)prompt_ids.size() + 32u >= max_seq) reset_context();
        bool use_samp = (temp > 1e-5f || repeat_penalty > 1.0001f);
        nan_cnt = 0;
        int next_id = 0;

        auto tp0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (cur_pos >= max_seq - 1) break;
            bool last = (i + 1 == prompt_ids.size());
            next_id = forward_single_submit(prompt_ids[i], cur_pos++, last, nan_cnt, last && use_samp);
        }
        if (use_samp && !prompt_ids.empty()) next_id = sample_top256(temp, top_p, repeat_penalty);
        double prefill_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tp0).count();
        prefill_tps = prompt_ids.size() / std::max(prefill_s, 1e-6);

        gen_tokens = 0;
        auto tg0 = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            if (next_id == model.eos_token_id || cur_pos >= max_seq - 1) break;
            on_token(bpe.decode_token(next_id, model));
            recent_tokens.push_back(next_id);
            if (recent_tokens.size() > 64) recent_tokens.erase(recent_tokens.begin());
            gen_tokens++;
            next_id = forward_single_submit(next_id, cur_pos++, true, nan_cnt, use_samp);
            if (use_samp) next_id = sample_top256(temp, top_p, repeat_penalty);
        }
        double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        decode_tps = gen_tokens / std::max(gen_s, 1e-6);
    }

    void generate(const std::string& prompt, int max_tokens, const std::function<void(const std::string&)>& on_token,
                  double& prefill_tps, double& decode_tps, int& gen_tokens, uint32_t& nan_cnt,
                  bool keep_context = true, float temp = 0.0f, float top_p = 0.95f, float repeat_penalty = 1.0f) {
        if (!keep_context) reset_context();
        std::string chat_str = (cur_pos == 0)
            ? ("<|im_start|>system\nYou are a concise AI assistant.<|im_end|>\n"
               "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")
            : ("<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n");
        int pt = 0;
        generate_raw(chat_str, max_tokens, on_token, prefill_tps, decode_tps, pt, gen_tokens, nan_cnt,
                     false, temp, top_p, repeat_penalty);
    }

    void destroy() {
        if (!dev) return;
        vkDeviceWaitIdle(dev);
        for (auto& b : owned_bufs) {
            if (b.mapped) vkUnmapMemory(dev, b.mem);
            if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
            if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        }
        owned_bufs.clear();
        if (pipe_gemv) vkDestroyPipeline(dev, pipe_gemv, nullptr);
        if (pipe_ops) vkDestroyPipeline(dev, pipe_ops, nullptr);
        if (pl_gemv) vkDestroyPipelineLayout(dev, pl_gemv, nullptr);
        if (pl_ops) vkDestroyPipelineLayout(dev, pl_ops, nullptr);
        if (dsl_gemv) vkDestroyDescriptorSetLayout(dev, dsl_gemv, nullptr);
        if (dsl_ops) vkDestroyDescriptorSetLayout(dev, dsl_ops, nullptr);
        if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        dev = VK_NULL_HANDLE;
    }
};

} // namespace dipolar
