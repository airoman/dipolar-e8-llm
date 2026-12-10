"""Independent offline verifier for raw Vulkan LLM kernel benchmark CSV."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("benchmarks/results/vulkan_llm_kernels.csv")
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        return 1

    groups = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["gpu_name"], row["gpu_type"], row["workload"], int(row["blocks8d"]), int(row["iters"]))
            groups[key].append((float(row["base_ms"]), float(row["dip_ms"]), float(row["ratio"])))

    print(f"Verified {len(groups)} (GPU, workload) groups from {csv_path}:")
    for (gpu, gtype, wname, blocks, iters), rows in groups.items():
        base = sorted(r[0] for r in rows)
        dip = sorted(r[1] for r in rows)
        rats = sorted(r[2] for r in rows)
        med_b = statistics.median(base)
        med_d = statistics.median(dip)
        med_r = statistics.median(rats)
        min_r = base[0] / dip[0]
        gscal = (blocks * 8 * iters) / (med_d * 1e6)
        print(f"  - [{gtype}] {gpu} | {wname}")
        print(f"      n={len(rows)} | base_med={med_b:.3f} ms | dip_med={med_d:.3f} ms | "
              f"ratio_med={med_r:.3f}x | min_ratio={min_r:.3f}x | {gscal:.2f} G scalars/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
