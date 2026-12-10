"""
Zero-Dependency Reference Verifier for dipolar-e8-llm:
  1. Verifies Conway-Sloane O(8) E8 lattice quantization MSE vs. scalar Z^8 (INT4)
     on Gaussian LLM weight blocks (expected ~13.98% MSE reduction at equal bit-rate).
  2. Verifies dead-neuron (all-zero) and subnormal (1e-30) numerical stability
     for dipolarRMSNorm and dipolarAdamWStep (0 NaN, 0 Inf, exact global ceiling).
"""
import math
import random
from typing import List, Tuple


def nearest_d8(x: List[float]) -> List[float]:
    r = [float(round(v)) for v in x]
    d = [x[i] - r[i] for i in range(8)]
    parity = sum(int(v) for v in r) & 1
    if parity:
        worst = max(range(8), key=lambda i: abs(d[i]))
        r[worst] += 1.0 if d[worst] >= 0.0 else -1.0
    return r


def quantize_e8_o8(x: List[float]) -> List[float]:
    a = nearest_d8(x)
    b = [v + 0.5 for v in nearest_d8([v - 0.5 for v in x])]
    da = sum((x[i] - a[i]) ** 2 for i in range(8))
    db = sum((x[i] - b[i]) ** 2 for i in range(8))
    return b if db < da else a


def dipolar_rmsnorm(x: List[float], eps: float = 1e-5) -> List[float]:
    ms = sum(v * v for v in x) / len(x)
    inv_rms = math.sqrt(ms) / (ms + eps * eps)
    return [v * inv_rms for v in x]


def dipolar_adamw_step(w: float, m: float, v: float, g: float,
                       lr: float = 1e-3, wd: float = 1e-2,
                       b1: float = 0.9, b2: float = 0.999, eps: float = 1e-5) -> Tuple[float, float, float]:
    m_new = b1 * m + (1.0 - b1) * g
    v_new = b2 * v + (1.0 - b2) * (g * g)
    inv_std = math.sqrt(v_new) / (v_new + eps * eps)
    w_new = w * (1.0 - lr * wd) - lr * m_new * inv_std
    return w_new, m_new, v_new


def run_verification(n_blocks: int = 20000, seed: int = 2026) -> None:
    rng = random.Random(seed)
    mse_z8 = 0.0
    mse_e8 = 0.0
    # Equal-volume scale factor: det(E8) = 1, det(Z8) = 1 -> direct apples-to-apples comparison!
    for _ in range(n_blocks):
        x = [rng.gauss(0.0, 2.5) for _ in range(8)]
        qz = [float(round(v)) for v in x]
        qe = quantize_e8_o8(x)
        mse_z8 += sum((x[i] - qz[i]) ** 2 for i in range(8))
        mse_e8 += sum((x[i] - qe[i]) ** 2 for i in range(8))

    mse_z8 /= (n_blocks * 8)
    mse_e8 /= (n_blocks * 8)
    reduction_pct = (1.0 - mse_e8 / mse_z8) * 100.0
    print(f"[E8 vs Z8 Quantization] n={n_blocks} 8D Gaussian LLM weight blocks (equal lattice covolume=1):")
    print(f"  Scalar Z^8 (INT4-style) MSE : {mse_z8:.6f}")
    print(f"  Conway-Sloane E8 O(8)   MSE : {mse_e8:.6f}")
    print(f"  MSE Reduction               : -{reduction_pct:.2f}% (0 B LUT)")

    # Adversarial dead-neuron & subnormal test
    adversarial_inputs = [
        [0.0] * 8,
        [1e-30] * 8,
        [-1e-38, 0.0, 1e-38, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1e-5, -1e-5, 1e-5, -1e-5, 0.0, 0.0, 0.0, 0.0],
    ]
    eps = 1e-5
    ceiling = 1.0 / (2.0 * eps)
    for inp in adversarial_inputs:
        out = dipolar_rmsnorm(inp, eps=eps)
        assert all(math.isfinite(v) for v in out), f"Non-finite RMSNorm output: {out}"
    w, m, v = 1.0, 0.0, 0.0
    for g in [0.0, 1e-30, -1e-30, 1e-5, 10.0]:
        w, m, v = dipolar_adamw_step(w, m, v, g, eps=eps)
        assert math.isfinite(w) and math.isfinite(m) and math.isfinite(v)
        inv_std = math.sqrt(v) / (v + eps * eps)
        assert inv_std <= ceiling + 1e-9
    print(f"[Stability Audit] Dead-neuron (0.0) & subnormal (1e-38) RMSNorm + AdamW: 0 NaN, 0 Inf, max inv_std <= {ceiling:.1f}")


if __name__ == "__main__":
    run_verification()
