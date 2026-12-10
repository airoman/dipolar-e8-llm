#!/usr/bin/env python3
"""
Pure-Python GGUF v3 tensor inspector & FP32 weight matrix extractor for local Ollama models.
Supports F32 (0), F16 (1), Q8_0 (8), and BF16 (30) tensors with zero external dependencies.
"""
import argparse
import math
import pathlib
import struct
import sys

GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def skip_val(f, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        f.read(fixed[vtype])
    elif vtype == 8:
        read_str(f)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fixed:
            f.read(fixed[et] * cnt)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF metadata type {vtype}")

def parse_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        arch = "unknown"
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            elif k == "general.architecture" and vt == 8:
                arch = read_str(f)
            else:
                skip_val(f, vt)
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype,
                            "type_name": GGUF_TYPES.get(ttype, f"T{ttype}"), "offset": offset})
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        return ver, arch, data_start, tensors

def decode_tensor_fp32(path, data_start, t, max_rows=4096):
    # GGUF dims are [cols (K), rows (M)] in column-major order (K contiguous)
    K, M = int(t["dims"][0]), int(t["dims"][1])
    M_use = min(M, max_rows)
    K_use = (K // 8) * 8
    ttype = t["type"]
    out = bytearray()
    with open(path, "rb") as f:
        f.seek(data_start + t["offset"])
        if ttype == 0:  # F32
            for _ in range(M_use):
                raw = f.read(K * 4)
                out.extend(raw[:K_use * 4])
        elif ttype == 1:  # F16
            for _ in range(M_use):
                vals = struct.unpack(f"<{K}e", f.read(K * 2))
                out.extend(struct.pack(f"<{K_use}f", *vals[:K_use]))
        elif ttype == 30:  # BF16
            for _ in range(M_use):
                u16s = struct.unpack(f"<{K}H", f.read(K * 2))
                u32s = [(u << 16) for u in u16s[:K_use]]
                out.extend(struct.pack(f"<{K_use}I", *u32s))
        elif ttype == 8:  # Q8_0: 32 weights per block = 2-byte f16 scale + 32 int8
            assert K % 32 == 0
            bpr = K // 32
            for _ in range(M_use):
                row = []
                for _b in range(bpr):
                    d = struct.unpack("<e", f.read(2))[0]
                    qs = struct.unpack("<32b", f.read(32))
                    for q in qs:
                        row.append(d * q)
                out.extend(struct.pack(f"<{K_use}f", *row[:K_use]))
        else:
            raise ValueError(f"Unsupported type {t['type_name']}")
    return M_use, K_use, bytes(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="Path to local Ollama GGUF blob")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--extract-dir", help="Directory to write extracted .fp32bin matrices")
    args = ap.parse_args()

    ver, arch, data_start, tensors = parse_gguf(args.gguf)
    print(f"GGUF v{ver} | arch={arch} | tensors={len(tensors)} | data_start={data_start}")
    supported = [t for t in tensors if len(t["dims"]) == 2 and t["type"] in (0, 1, 8, 30) and t["dims"][0] >= 512 and t["dims"][1] >= 512]
    print(f"2D high-precision tensors (F32/F16/BF16/Q8_0, >=512x512): {len(supported)}")
    if args.list:
        for t in supported[:30]:
            print(f"  {t['name']:45s} | dims={t['dims']} | type={t['type_name']}")
    if args.extract_dir:
        out_dir = pathlib.Path(args.extract_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Pick up to 3 diverse real layers (attention Q/K/V/O, FFN/router, or output/embedding)
        chosen = []
        for kw in ("attn_q", "attn_o", "ffn_gate", "ffn_down", "token_embd", "output"):
            for t in supported:
                if kw in t["name"] and t not in chosen:
                    chosen.append(t)
                    break
            if len(chosen) >= 3:
                break
        if len(chosen) < 3:
            for t in supported:
                if t not in chosen:
                    chosen.append(t)
                if len(chosen) >= 3:
                    break
        manifest = []
        for idx, t in enumerate(chosen):
            M, K, raw = decode_tensor_fp32(args.gguf, data_start, t, max_rows=4096)
            bin_path = out_dir / f"real_layer_{idx}.fp32bin"
            with open(bin_path, "wb") as bf:
                bf.write(struct.pack("<II", M, K))
                bf.write(raw)
            manifest.append(f"{bin_path.name}|{t['name']}|{t['type_name']}|{M}|{K}")
            print(f"Extracted [{idx}] {t['name']} ({t['type_name']}) -> {M}x{K} ({len(raw)//1024} KB)")
        (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
