#!/usr/bin/env python3
"""
One-Command Local Ollama GGUF -> Vulkan 1.4 Dense E8 GEMV Benchmark (4.625 / 3.625 / 2.625 bpw).

Auto-detects the largest local Ollama GGUF model, extracts real high-precision weight matrices
(F32 / F16 / BF16 / Q8_0) to a temporary directory, compiles & runs the standalone Vulkan 1.4
Dense E8 Superblock GEMV benchmark across EVERY detected GPU (NVIDIA, AMD iGPU/RDNA, Intel Arc),
and cleans up the temporary extracted matrices automatically.
"""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def find_largest_ollama_gguf():
    blobs = pathlib.Path.home() / ".ollama" / "models" / "blobs"
    if not blobs.exists():
        return None
    best = None
    for p in blobs.iterdir():
        if p.is_file() and p.stat().st_size > 100_000_000:
            with open(p, "rb") as f:
                if f.read(4) == b"GGUF":
                    if best is None or p.stat().st_size > best.stat().st_size:
                        best = p
    return best


def find_vulkan_sdk():
    vk = os.environ.get("VULKAN_SDK")
    if vk and pathlib.Path(vk).exists():
        return pathlib.Path(vk)
    for base in (pathlib.Path("C:/VulkanSDK"), pathlib.Path("/usr")):
        if base.exists():
            cands = sorted(base.iterdir(), reverse=True)
            for c in cands:
                if (c / "Include" / "vulkan" / "vulkan.h").exists() or (c / "include" / "vulkan" / "vulkan.h").exists():
                    return c
    return None


def compile_benchmark(src_cpp, out_exe):
    vk = find_vulkan_sdk()
    if vk is None:
        print("ERROR: VULKAN_SDK not found. Install LunarG Vulkan SDK and set VULKAN_SDK.", file=sys.stderr)
        sys.exit(1)

    if os.name == "nt":
        inc = vk / "Include"
        lib = vk / "Lib" / "vulkan-1.lib"
        # Try clang++ first, then g++, then MSVC cl
        for compiler in ("clang++", "g++"):
            if shutil.which(compiler):
                cmd = [compiler, "-O3", "-std=c++20", f"-I{inc}", str(src_cpp), str(lib), "-o", str(out_exe)]
                print(f"[Build] {' '.join(cmd)}")
                subprocess.run(cmd, check=True)
                return
        if shutil.which("cl"):
            cmd = ["cl", "/O2", "/std:c++20", "/EHsc", f"/I{inc}", str(src_cpp), str(lib), f"/Fe:{out_exe}"]
            print(f"[Build] {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            return
        print("ERROR: No C++20 compiler (clang++, g++, or MSVC cl) found in PATH.", file=sys.stderr)
        sys.exit(1)
    else:
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            print("ERROR: Neither clang++ nor g++ found in PATH.", file=sys.stderr)
            sys.exit(1)
        cmd = [compiler, "-O3", "-std=c++20", str(src_cpp), "-lvulkan", "-o", str(out_exe)]
        print(f"[Build] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=str, default=None, help="Path to GGUF model file")
    ap.add_argument("--demo", action="store_true", help="Run standalone synthetic benchmark (no Ollama needed)")
    args = ap.parse_args()

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="dipolar_e8_"))
    try:
        if args.demo:
            src = ROOT / "benchmarks" / "bench_turbo_e8_vulkan.cpp"
            exe = tmp_dir / ("bench_demo.exe" if os.name == "nt" else "bench_demo")
            compile_benchmark(src, exe)
            subprocess.run([str(exe), str(ROOT / "shaders"), str(tmp_dir / "demo_out.csv")], check=True)
            return

        gguf = pathlib.Path(args.gguf) if args.gguf else find_largest_ollama_gguf()
        if gguf is None or not gguf.exists():
            print("No local Ollama GGUF model found. Running standalone --demo mode instead...")
            src = ROOT / "benchmarks" / "bench_turbo_e8_vulkan.cpp"
            exe = tmp_dir / ("bench_demo.exe" if os.name == "nt" else "bench_demo")
            compile_benchmark(src, exe)
            subprocess.run([str(exe), str(ROOT / "shaders"), str(tmp_dir / "demo_out.csv")], check=True)
            return

        print(f"[Ollama] Detected GGUF model: {gguf} ({gguf.stat().st_size / 1e9:.2f} GB)")
        extract_dir = tmp_dir / "weights"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "extract_ollama_gguf_layers.py"), str(gguf), "--extract-dir", str(extract_dir)],
            check=True,
        )

        src = ROOT / "benchmarks" / "bench_dense_bpw_gemma4_vulkan.cpp"
        exe = tmp_dir / ("bench_dense_bpw.exe" if os.name == "nt" else "bench_dense_bpw")
        compile_benchmark(src, exe)

        out_csv = ROOT / "benchmarks" / "results" / "vulkan_dense_bpw_e8_gemma4.csv"
        print(f"[Run] Executing Dense E8 (4.625 / 3.625 / 2.625 bpw) Vulkan 1.4 benchmark on all GPUs...")
        subprocess.run([str(exe), str(extract_dir)], cwd=ROOT, check=True)
        print(f"[Done] Results written to {out_csv}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
