#pragma once
/*
 * Dipolar E8 LLM v1.4.0 — Zero-Copy Page-Aligned `.e8bin` Pre-Packed Weight Cache
 *
 * Eliminates GGUF FP32 dequantization RAM spikes and 3–60s startup packing time:
 *   - First run (or `dipolar-llm pack`) writes `<model>.e8b<bits>f<fwht>.e8bin`
 *   - Every tensor blob is 16,384-byte (16 KB) aligned for Apple Silicon M1–M5
 *     zero-copy `mmap` + `MTLDevice::newBufferWithBytesNoCopy`
 *   - Android / Vulkan / Linux / Windows load pre-packed E8 superblocks directly
 *     without holding FP32 weights in RAM (prevents LMK OOM on 6–8 GB phones).
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace dipolar_cache {

static constexpr uint32_t E8BIN_MAGIC   = 0x31423845u; // "E8B1"
static constexpr uint32_t E8BIN_VERSION = 1u;
static constexpr uint64_t E8BIN_ALIGN   = 16384ull;    // Apple Silicon 16 KB VM page size

enum TensorKind : uint32_t {
    TK_VOCAB_BLOB   = 1u, // Packed vocab + merges strings
    TK_TOK_EMBD_F16 = 2u, // uint16_t[vocab_size * dim]
    TK_OUT_NORM_F32 = 3u, // float[dim]
    TK_LM_DATA      = 4u,
    TK_LM_META      = 5u,
    TK_LM_COSET     = 6u,
    TK_ATTN_NORM    = 7u,
    TK_FFN_NORM     = 8u,
    TK_QKV_BIAS     = 9u,
    TK_WQ_DATA      = 10u, TK_WQ_META = 11u, TK_WQ_COSET = 12u,
    TK_WK_DATA      = 13u, TK_WK_META = 14u, TK_WK_COSET = 15u,
    TK_WV_DATA      = 16u, TK_WV_META = 17u, TK_WV_COSET = 18u,
    TK_WO_DATA      = 19u, TK_WO_META = 20u, TK_WO_COSET = 21u,
    TK_WG_DATA      = 22u, TK_WG_META = 23u, TK_WG_COSET = 24u,
    TK_WU_DATA      = 25u, TK_WU_META = 26u, TK_WU_COSET = 27u,
    TK_WD_DATA      = 28u, TK_WD_META = 29u, TK_WD_COSET = 30u,
};

#pragma pack(push, 1)
struct E8BinHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t bits;
    uint32_t fwht_block;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    int32_t  eos_token_id;
    uint32_t is_neox;
    float    rope_theta;
    float    rms_eps;
    uint64_t source_gguf_size;
    uint32_t entry_count;
    uint32_t reserved[7]; // Pads header to 88 bytes
};

struct E8BinEntry {
    uint32_t kind;
    int32_t  layer;   // -1 for global tensors
    uint64_t offset;  // 16 KB aligned file offset
    uint64_t nbytes;  // Exact payload byte count
};
#pragma pack(pop)

inline std::string default_cache_path(const std::string& gguf_path, uint32_t bits, uint32_t fwht) {
    return gguf_path + ".e8b" + std::to_string(bits) + "f" + std::to_string(fwht) + ".e8bin";
}

inline uint64_t align_up(uint64_t v, uint64_t a = E8BIN_ALIGN) {
    return ((v + a - 1ull) / a) * a;
}

struct CacheWriteBlob {
    uint32_t kind;
    int32_t  layer;
    const void* ptr;
    uint64_t nbytes;
};

inline bool write_e8bin(const std::string& path,
                        const E8BinHeader& hdr_in,
                        const std::vector<CacheWriteBlob>& blobs) {
    std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    E8BinHeader hdr = hdr_in;
    hdr.magic = E8BIN_MAGIC;
    hdr.version = E8BIN_VERSION;
    hdr.entry_count = (uint32_t)blobs.size();

    uint64_t table_end = sizeof(E8BinHeader) + (uint64_t)blobs.size() * sizeof(E8BinEntry);
    uint64_t cur_off = align_up(table_end);

    std::vector<E8BinEntry> entries(blobs.size());
    for (size_t i = 0; i < blobs.size(); ++i) {
        entries[i].kind = blobs[i].kind;
        entries[i].layer = blobs[i].layer;
        entries[i].offset = cur_off;
        entries[i].nbytes = blobs[i].nbytes;
        cur_off = align_up(cur_off + std::max<uint64_t>(blobs[i].nbytes, 16ull));
    }

    f.write((const char*)&hdr, sizeof(hdr));
    f.write((const char*)entries.data(), (std::streamsize)(entries.size() * sizeof(E8BinEntry)));

    static const std::vector<uint8_t> zeros(E8BIN_ALIGN, 0);
    uint64_t file_pos = table_end;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (entries[i].offset > file_pos) {
            uint64_t pad = entries[i].offset - file_pos;
            f.write((const char*)zeros.data(), (std::streamsize)pad);
            file_pos += pad;
        }
        if (blobs[i].nbytes > 0 && blobs[i].ptr) {
            f.write((const char*)blobs[i].ptr, (std::streamsize)blobs[i].nbytes);
            file_pos += blobs[i].nbytes;
        }
    }
    if (cur_off > file_pos) {
        f.write((const char*)zeros.data(), (std::streamsize)(cur_off - file_pos));
    }
    f.flush();
    if (!f.good()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    f.close();
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp_path, path, ec);
    }
    return !ec;
}

inline std::vector<uint8_t> encode_vocab_blob(const std::vector<std::string>& vocab,
                                              const std::vector<std::pair<std::string, int>>& merges) {
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) {
        const uint8_t* p = (const uint8_t*)&v;
        out.insert(out.end(), p, p + 4);
    };
    put_u32((uint32_t)vocab.size());
    for (const auto& s : vocab) {
        put_u32((uint32_t)s.size());
        out.insert(out.end(), s.begin(), s.end());
    }
    put_u32((uint32_t)merges.size());
    for (const auto& kv : merges) {
        put_u32((uint32_t)kv.first.size());
        out.insert(out.end(), kv.first.begin(), kv.first.end());
        uint32_t r = (uint32_t)kv.second;
        put_u32(r);
    }
    return out;
}

inline bool decode_vocab_blob(const uint8_t* data, size_t nbytes,
                              std::vector<std::string>& vocab,
                              std::vector<std::pair<std::string, int>>& merges) {
    size_t pos = 0;
    auto get_u32 = [&](uint32_t& v) -> bool {
        if (pos + 4 > nbytes) return false;
        memcpy(&v, data + pos, 4);
        pos += 4;
        return true;
    };
    uint32_t nv = 0;
    if (!get_u32(nv)) return false;
    vocab.resize(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        uint32_t slen = 0;
        if (!get_u32(slen) || pos + slen > nbytes) return false;
        vocab[i].assign((const char*)(data + pos), slen);
        pos += slen;
    }
    uint32_t nm = 0;
    if (!get_u32(nm)) return false;
    merges.resize(nm);
    for (uint32_t i = 0; i < nm; ++i) {
        uint32_t slen = 0;
        if (!get_u32(slen) || pos + slen > nbytes) return false;
        merges[i].first.assign((const char*)(data + pos), slen);
        pos += slen;
        uint32_t rk = 0;
        if (!get_u32(rk)) return false;
        merges[i].second = (int)rk;
    }
    return true;
}

} // namespace dipolar_cache
