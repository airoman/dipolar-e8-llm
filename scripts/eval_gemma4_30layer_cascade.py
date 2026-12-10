#!/usr/bin/env python3
"""
30-Layer Deep Residual Cascade & Per-Layer Quantization Benchmark on Real Ollama GGUF Weights.

Evaluates Dense E8 Superblock Quantization (4.625 / 3.625 / 2.625 bpw, 0 B LUT)
vs. equal-BPW scalar block-32 baselines (Q4_0 / Q3_0 / Q2_0) across all 30 consecutive
real Transformer blocks (blk.0 .. blk.29) of a local Ollama GGUF model (e.g. Gemma-4-26B-A4B).

Measures:
  1. Per-layer direct projection (y = W_l @ x): RelErr, CosSim, Softmax KL-divergence
  2. 30-layer deep residual cascade (h_{l+1} = RMSNorm(h_l + 0.25 * (W_l @ h_l))):
     cumulative hidden-state drift across 30 consecutive real layers.
"""
import argparse
import csv
import math
import pathlib
import struct
import sys
import numpy as np

from extract_ollama_gguf_layers import parse_gguf


def decode_q8_0_fast(f, data_start, t, max_rows=None):
    """Fast NumPy decoder for GGUF Q8_0 (32 weights/block = 2-byte FP16 scale + 32 int8)."""
    K, M = int(t["dims"][0]), int(t["dims"][1])
    M_use = M if max_rows is None else min(M, max_rows)
    assert K % 32 == 0, f"K={K} not divisible by 32"
    n_blocks = (M_use * K) // 32
    f.seek(data_start + t["offset"])
    raw = f.read(n_blocks * 34)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)                 # (n_blocks, 32)
    W = (qs * scales).reshape(M_use, K)
    return W


def quantize_scalar_q_block32(W, qmax):
    """Scalar block-32 symmetric quantization (Q4_0: qmax=7, Q3_0: qmax=3, Q2_0: qmax=1)."""
    M, K = W.shape
    blocks = W.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    # FP16 scale matching GGUF Q4_0/Q3_0/Q2_0 storage
    scale = (amax / float(qmax)).astype(np.float16).astype(np.float32)
    inv_scale = np.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = np.clip(np.rint(blocks * inv_scale), -qmax, qmax)
    return (q * scale).reshape(M, K)


def quantize_e8_dense_superblock64(W, bits):
    """
    Exact NumPy match to shaders/dipolar_e8_dense_bpw.comp:
      - 64-weight superblock = 8 consecutive E8 (8D) blocks
      - Shared 2xFP16 scales per superblock: d_int (even-sum D8) & d_half (D8 + 1/2)
      - 8-bit coset bitmask (1 bit per E8 block)
      - True physical VRAM: 4.625 bpw (4-bit), 3.625 bpw (3-bit), 2.625 bpw (2-bit), 0 B LUT
    """
    M, K = W.shape
    assert K % 64 == 0, f"K={K} not divisible by 64"
    qmax = (1 << (bits - 1)) - 1  # 7, 3, 1
    sb = W.reshape(-1, 8, 8)      # (N_sb, 8_e8_blocks, 8_coords)

    # Shared FP16 scales per 64-weight superblock
    amax_sb = np.max(np.abs(sb), axis=(1, 2), keepdims=True)
    d_int = (amax_sb / float(qmax)).astype(np.float16).astype(np.float32)
    d_half = (amax_sb / (float(qmax) + 0.5)).astype(np.float16).astype(np.float32)

    inv_int = np.where(d_int > 1e-12, 1.0 / d_int, 0.0)
    inv_half = np.where(d_half > 1e-12, 1.0 / d_half, 0.0)

    # Candidate A: D8 integer lattice (even coordinate sum)
    y0 = sb * inv_int
    q0 = np.clip(np.rint(y0), -qmax, qmax)
    sum0 = np.sum(q0, axis=2).astype(np.int32)
    odd0 = (sum0 & 1) != 0
    if np.any(odd0):
        # Flip coordinate with largest rounding residual |y0 - q0|
        err0 = y0 - q0
        idx0 = np.argmax(np.abs(err0), axis=2)  # (N_sb, 8)
        # Gather sign and apply parity flip where odd0
        b_i, e_i = np.where(odd0)
        c_i = idx0[b_i, e_i]
        cur = q0[b_i, e_i, c_i]
        step = np.where(err0[b_i, e_i, c_i] >= 0.0, 1.0, -1.0)
        nxt = cur + step
        # If out of bounds [-qmax, qmax], flip in opposite direction
        nxt = np.where(nxt > qmax, cur - 1.0, np.where(nxt < -qmax, cur + 1.0, nxt))
        q0[b_i, e_i, c_i] = nxt
    rec0 = q0 * d_int
    dist0 = np.sum((sb - rec0) ** 2, axis=2)  # (N_sb, 8)

    # Candidate B: D8 + 1/2 half-integer coset (even shifted sum)
    y1 = sb * inv_half - 0.5
    q1 = np.clip(np.rint(y1), -qmax - 1, qmax)
    sum1 = np.sum(q1, axis=2).astype(np.int32)
    odd1 = (sum1 & 1) != 0
    if np.any(odd1):
        err1 = y1 - q1
        idx1 = np.argmax(np.abs(err1), axis=2)
        b_i, e_i = np.where(odd1)
        c_i = idx1[b_i, e_i]
        cur = q1[b_i, e_i, c_i]
        step = np.where(err1[b_i, e_i, c_i] >= 0.0, 1.0, -1.0)
        nxt = cur + step
        nxt = np.where(nxt > qmax, cur - 1.0, np.where(nxt < -qmax - 1, cur + 1.0, nxt))
        q1[b_i, e_i, c_i] = nxt
    rec1 = (q1 + 0.5) * d_half
    dist1 = np.sum((sb - rec1) ** 2, axis=2)  # (N_sb, 8)

    # Pick minimum-distortion coset per 8D E8 block (1 bit per block)
    use_half = (dist1 < dist0)[..., None]
    rec = np.where(use_half, rec1, rec0)
    return rec.reshape(M, K)


def rms_norm(v, eps=1e-6):
    return v / math.sqrt(float(np.mean(v * v)) + eps)


def softmax_kl(ref, approx):
    """KL(softmax(ref) || softmax(approx)) with temperature normalized to unit std."""
    r_std = float(np.std(ref)) + 1e-12
    r = (ref - float(np.max(ref))) / r_std
    a = (approx - float(np.max(approx))) / r_std
    p = np.exp(r)
    p /= np.sum(p)
    q = np.exp(a)
    q /= np.sum(q)
    return float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12))))


def metrics(ref, approx):
    rel = float(np.linalg.norm(approx - ref) / (np.linalg.norm(ref) + 1e-12))
    cos = float(np.dot(ref, approx) / (np.linalg.norm(ref) * np.linalg.norm(approx) + 1e-12))
    kl = softmax_kl(ref, approx)
    return rel, cos, kl


def find_default_gguf():
    blobs_dir = pathlib.Path.home() / ".ollama" / "models" / "blobs"
    if not blobs_dir.exists():
        return None
    best = None
    for p in blobs_dir.iterdir():
        if p.is_file() and p.stat().st_size > 100_000_000:
            with open(p, "rb") as f:
                if f.read(4) == b"GGUF":
                    if best is None or p.stat().st_size > best.stat().st_size:
                        best = p
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=str, default=None, help="Path to local Ollama GGUF blob")
    ap.add_argument("--out-csv", type=str,
                    default=str(pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "results" / "gemma4_30layer_cascade.csv"))
    args = ap.parse_args()

    gguf_path = pathlib.Path(args.gguf) if args.gguf else find_default_gguf()
    if gguf_path is None or not gguf_path.exists():
        print("ERROR: No local Ollama GGUF blob found. Pass --gguf <path>.", file=sys.stderr)
        sys.exit(1)

    ver, arch, data_start, tensors = parse_gguf(str(gguf_path))
    print(f"Loaded GGUF v{ver} | arch={arch} | {gguf_path.name}")

    # Collect all blk.<L>.ffn_down.weight (or fallback to any blk.<L>.* Q8_0 2D tensor)
    layer_tensors = []
    for L in range(64):
        cand = [t for t in tensors if t["name"] == f"blk.{L}.ffn_down.weight" and t["type"] == 8]
        if not cand:
            cand = [t for t in tensors if t["name"].startswith(f"blk.{L}.") and t["type"] == 8 and len(t["dims"]) == 2 and t["dims"][0] % 64 == 0]
        if cand:
            layer_tensors.append((L, cand[0]))

    print(f"Found {len(layer_tensors)} consecutive real Q8_0 Transformer layers (blk.0 .. blk.{layer_tensors[-1][0]})")

    rng = np.random.default_rng(2026)
    # Determine common residual hidden dimension D from first layer
    K0, M0 = int(layer_tensors[0][1]["dims"][0]), int(layer_tensors[0][1]["dims"][1])
    D = min(M0, K0)
    D = (D // 64) * 64
    print(f"Matrix shape: {M0}x{K0} | Cascade residual dimension D={D}")

    modes = [
        ("E8-4.625bpw", "e8", 4),
        ("Q4_0-4.50bpw", "q", 7),
        ("E8-3.625bpw", "e8", 3),
        ("Q3_0-3.50bpw", "q", 3),
        ("E8-2.625bpw", "e8", 2),
        ("Q2_0-2.50bpw", "q", 1),
    ]

    # Hidden state vectors for the 30-layer deep residual cascade
    h_ref = rms_norm(rng.standard_normal(D).astype(np.float32))
    h_modes = {name: h_ref.copy() for name, _, _ in modes}
    alpha = 0.25  # Residual branch scaling (standard Pre-LN Transformer scale)

    rows = []
    with open(gguf_path, "rb") as f:
        for L, t in layer_tensors:
            W = decode_q8_0_fast(f, data_start, t)
            M, K = W.shape
            # Ensure K divisible by 64
            K64 = (K // 64) * 64
            W = W[:, :K64]
            x_probe = rms_norm(rng.standard_normal(K64).astype(np.float32))
            y_ref = W @ x_probe

            # Cascade step on D x D core sub-projection of real layer weights
            W_core = W[:D, :D]
            h_ref_next = rms_norm(h_ref + alpha * rms_norm(W_core @ h_ref))

            layer_stats = {}
            for name, kind, param in modes:
                if kind == "e8":
                    Wq = quantize_e8_dense_superblock64(W, param)
                else:
                    Wq = quantize_scalar_q_block32(W, param)

                # 1. Per-layer direct projection metrics
                y_q = Wq @ x_probe
                l_rel, l_cos, l_kl = metrics(y_ref, y_q)

                # 2. Cumulative 30-layer residual cascade metrics
                Wq_core = Wq[:D, :D]
                h_prev = h_modes[name]
                h_next = rms_norm(h_prev + alpha * rms_norm(Wq_core @ h_prev))
                h_modes[name] = h_next
                c_rel, c_cos, c_kl = metrics(h_ref_next, h_next)

                layer_stats[name] = (l_rel, l_cos, l_kl, c_rel, c_cos, c_kl)
                rows.append({
                    "layer": L,
                    "tensor": t["name"],
                    "M": M,
                    "K": K64,
                    "method": name,
                    "layer_rel_err": f"{l_rel:.6f}",
                    "layer_cos_sim": f"{l_cos:.6f}",
                    "layer_kl_div": f"{l_kl:.6f}",
                    "cascade_rel_err": f"{c_rel:.6f}",
                    "cascade_cos_sim": f"{c_cos:.6f}",
                    "cascade_kl_div": f"{c_kl:.6f}",
                })

            h_ref = h_ref_next
            if L in (0, 9, 19, len(layer_tensors) - 1):
                e4 = layer_stats["E8-4.625bpw"]
                q4 = layer_stats["Q4_0-4.50bpw"]
                e3 = layer_stats["E8-3.625bpw"]
                q3 = layer_stats["Q3_0-3.50bpw"]
                e2 = layer_stats["E8-2.625bpw"]
                q2 = layer_stats["Q2_0-2.50bpw"]
                print(
                    f"[blk.{L:2d}] 4b CascCos: E8={e4[4]:.5f} vs Q4={q4[4]:.5f} (KL {e4[5]:.5f} vs {q4[5]:.5f}) | "
                    f"3b CascCos: E8={e3[4]:.5f} vs Q3={q3[4]:.5f} (KL {e3[5]:.5f} vs {q3[5]:.5f}) | "
                    f"2b CascCos: E8={e2[4]:.5f} vs Q2={q2[4]:.5f} (KL {e2[5]:.5f} vs {q2[5]:.5f})"
                )

    out_path = pathlib.Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== 30-LAYER SUMMARY (FINAL LAYER blk.29 CASCADE & 30-LAYER MEAN) ===")
    for e_name, q_name in [("E8-4.625bpw", "Q4_0-4.50bpw"), ("E8-3.625bpw", "Q3_0-3.50bpw"), ("E8-2.625bpw", "Q2_0-2.50bpw")]:
        e_rows = [r for r in rows if r["method"] == e_name]
        q_rows = [r for r in rows if r["method"] == q_name]
        e_mean_rel = np.mean([float(r["layer_rel_err"]) for r in e_rows])
        q_mean_rel = np.mean([float(r["layer_rel_err"]) for r in q_rows])
        e_mean_kl = np.mean([float(r["layer_kl_div"]) for r in e_rows])
        q_mean_kl = np.mean([float(r["layer_kl_div"]) for r in q_rows])
        e_fin = e_rows[-1]
        q_fin = q_rows[-1]
        rel_drop = 100.0 * (e_mean_rel - q_mean_rel) / q_mean_rel
        kl_drop = 100.0 * (e_mean_kl - q_mean_kl) / q_mean_kl
        c_kl_drop = 100.0 * (float(e_fin["cascade_kl_div"]) - float(q_fin["cascade_kl_div"])) / float(q_fin["cascade_kl_div"])
        print(
            f"{e_name:12s} vs {q_name:12s} | "
            f"30L-Mean RelErr: {e_mean_rel:.4f} vs {q_mean_rel:.4f} ({rel_drop:+.1f}%) | "
            f"30L-Mean KL: {e_mean_kl:.5f} vs {q_mean_kl:.5f} ({kl_drop:+.1f}%) | "
            f"Final Cascade Cos: {float(e_fin['cascade_cos_sim']):.5f} vs {float(q_fin['cascade_cos_sim']):.5f} | "
            f"Final Cascade KL: {float(e_fin['cascade_kl_div']):.5f} vs {float(q_fin['cascade_kl_div']):.5f} ({c_kl_drop:+.1f}%)"
        )
    print(f"Saved CSV: {out_path}")


if __name__ == "__main__":
    main()
