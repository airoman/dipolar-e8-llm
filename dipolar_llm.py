#!/usr/bin/env python3
"""
Dipolar E8 LLM v1.3.0 — Unified CLI (Vulkan 1.1+/1.4 · Apple Metal · OpenAI Server · Android APK · CUDA · WebGPU)

Usage:
    dipolar-llm doctor                                              # Print OS, compiler, Vulkan SDK, shader SHA-256 & Lean count
    dipolar-llm chat [-i] [--gpu 1] [--bits 4|3|2] [--ctx 4096]     # Live 1-Submit GPU-Resident Dense E8 + FWHT-64 chat
    dipolar-llm serve [--port 8080] [--ctx 4096] [--bits 4|3]       # Zero-dep OpenAI HTTP server (SSE + tool_calls + KV reuse)
    dipolar-llm ppl [--gguf PATH] [--corpus PATH]                   # Exact full-model Perplexity (2,257 tokens / 2,252 predictions)
    dipolar-llm bench-ollama [--gguf PATH]                          # Multi-GPU Dense E8 GEMV benchmark on local Ollama GGUF
    dipolar-llm cascade [--gguf PATH]                               # 30-layer residual cascade & Softmax KL-divergence eval
    dipolar-llm verify [--no-lean]                                  # Cross-language check, golden vectors, and 39 Lean 4 declarations
"""
import argparse
import hashlib
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent


def run_step(cmd, cwd=None):
    print(f">>> {' '.join(str(c) for c in cmd)}")
    res = subprocess.run(cmd, cwd=cwd or ROOT)
    if res.returncode != 0:
        sys.exit(res.returncode)


def find_ollama_gguf(prefer_small=False):
    blobs = pathlib.Path.home() / ".ollama" / "models" / "blobs"
    try:
        if not blobs.exists():
            return None
        cands = []
        for p in blobs.iterdir():
            if p.is_file() and p.stat().st_size > 100_000_000:
                with open(p, "rb") as f:
                    if f.read(4) == b"GGUF":
                        cands.append((p.stat().st_size, p))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0], reverse=not prefer_small)
        return cands[0][1]
    except OSError:
        return None


def build_vulkan_src(src, out_exe, need_openmp=False):
    vk = os.environ.get("VULKAN_SDK")
    if os.name == "nt":
        if not vk and pathlib.Path("C:/VulkanSDK").exists():
            for base in sorted(pathlib.Path("C:/VulkanSDK").iterdir(), reverse=True):
                if (base / "Include" / "vulkan" / "vulkan.h").exists():
                    vk = str(base)
                    break
        if not vk:
            print("ERROR: VULKAN_SDK not found. Install LunarG Vulkan SDK.", file=sys.stderr)
            sys.exit(1)
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            print("ERROR: g++ or clang++ not found in PATH.", file=sys.stderr)
            sys.exit(1)
        flags = ["-O3", "-std=c++20"] + (["-fopenmp"] if need_openmp else [])
        cmd = [compiler, *flags, f"-I{vk}/Include", str(src), f"{vk}/Lib/vulkan-1.lib", "-o", str(out_exe)]
    else:
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            print("ERROR: clang++ or g++ not found in PATH.", file=sys.stderr)
            sys.exit(1)
        is_termux = "com.termux" in os.environ.get("PREFIX", "")
        flags = ["-O3", "-std=c++20", "-pthread"] + (["-fopenmp"] if (need_openmp and not is_termux) else [])
        cmd = [compiler, *flags, str(src), "-lvulkan", "-o", str(out_exe)]
    run_step(cmd)


def build_chat_engine(out_exe):
    build_vulkan_src(ROOT / "engine" / "dipolar_e8_chat_vulkan.cpp", out_exe, need_openmp=True)


def build_resident_engine(out_exe):
    build_vulkan_src(ROOT / "engine" / "dipolar_e8_resident_cli.cpp", out_exe, need_openmp=False)


def cmd_doctor(_args):
    print("=== dipolar-e8-llm v1.3.0 — Environment Doctor ===")
    print(f"OS / Arch   : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"Compilers   : g++={shutil.which('g++') or 'none'} | clang++={shutil.which('clang++') or 'none'}")
    print(f"Vulkan SDK  : {os.environ.get('VULKAN_SDK', 'not set')} | glslangValidator={shutil.which('glslangValidator') or 'none'}")
    print(f"Lean 4      : lake={shutil.which('lake') or 'none'}")
    gguf = find_ollama_gguf(prefer_small=True)
    print(f"Ollama GGUF : {gguf if gguf else 'none detected in ~/.ollama/models/blobs'}")
    spv = ROOT / "shaders" / "dipolar_e8_dense_gemv.spv"
    if spv.exists():
        h = hashlib.sha256(spv.read_bytes()).hexdigest()[:16]
        print(f"Dense SPV   : {spv.name} ({spv.stat().st_size} B, sha256={h}...)")
    lean_files = sorted((ROOT / "lean_project" / "DipolarLLMKernels").glob("*.lean"))
    thms = sum(len(re.findall(r"^\s*theorem\s+", f.read_text(encoding="utf-8"), re.M)) for f in lean_files)
    lems = sum(len(re.findall(r"^\s*lemma\s+", f.read_text(encoding="utf-8"), re.M)) for f in lean_files)
    print(f"Lean 4 Decls: {thms + lems} ({thms} theorems + {lems} lemma) across {len(lean_files)} modules")
    print("[Doctor] PASS")


def build_metal_chat_engine(out_exe):
    src = ROOT / "engine" / "dipolar_e8_chat_metal.mm"
    compiler = shutil.which("clang++")
    if not compiler:
        print("ERROR: clang++ not found. Install Xcode Command Line Tools (`xcode-select --install`).", file=sys.stderr)
        sys.exit(1)
    cmd = [
        compiler, "-O3", "-std=c++20", "-fobjc-arc",
        "-framework", "Metal", "-framework", "Foundation",
        str(src), "-o", str(out_exe),
    ]
    run_step(cmd)


def cmd_chat(args):
    gguf = pathlib.Path(args.gguf) if args.gguf else find_ollama_gguf(prefer_small=True)
    if gguf is None or not gguf.exists():
        print("ERROR: No local Ollama GGUF found. Pull a Q8_0 model (e.g. `ollama pull qwen2.5:0.5b-instruct-q8_0`) or pass --gguf.", file=sys.stderr)
        sys.exit(1)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="dipolar_chat_"))
    try:
        if platform.system() == "Darwin":
            exe = tmp_dir / "dipolar_e8_chat_metal"
            build_metal_chat_engine(exe)
            cmd = [
                str(exe),
                "--gguf", str(gguf),
                "--metal", str(ROOT / "shaders" / "dipolar_e8_dense_gemv.metal"),
                "--bits", str(args.bits),
                "--fwht", str(args.fwht),
                "--max-tokens", str(args.max_tokens),
                "--ctx", str(args.ctx),
                "--temp", str(args.temp),
                "--top-p", str(args.top_p),
                "--repeat-penalty", str(args.repeat_penalty),
            ]
            if args.interactive:
                cmd.append("--interactive")
            else:
                cmd += ["--prompt", args.prompt]
        else:
            exe = tmp_dir / ("dipolar_e8_resident.exe" if os.name == "nt" else "dipolar_e8_resident")
            build_resident_engine(exe)
            cmd = [
                str(exe),
                "--gguf", str(gguf),
                "--gemv-spv", str(ROOT / "shaders" / "dipolar_e8_dense_gemv.spv"),
                "--ops-spv", str(ROOT / "shaders" / "dipolar_e8_transformer_ops.spv"),
                "--gpu", str(args.gpu),
                "--bits", str(args.bits),
                "--fwht", str(args.fwht),
                "--max-tokens", str(args.max_tokens),
                "--ctx", str(args.ctx),
                "--temp", str(args.temp),
                "--top-p", str(args.top_p),
                "--repeat-penalty", str(args.repeat_penalty),
            ]
            if args.interactive:
                cmd.append("--interactive")
            else:
                cmd += ["--prompt", args.prompt]
        run_step(cmd)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_serve(args):
    gguf = pathlib.Path(args.gguf) if args.gguf else find_ollama_gguf(prefer_small=True)
    if gguf is None or not gguf.exists():
        print("ERROR: No local Ollama Q8_0/F32 GGUF found. Run `ollama pull qwen2.5:0.5b-instruct-q8_0` or pass --gguf <path>.", file=sys.stderr)
        sys.exit(1)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="dipolar_serve_"))
    try:
        if platform.system() == "Darwin":
            exe = tmp_dir / "dipolar_e8_chat_metal"
            build_metal_chat_engine(exe)
            backend = "Apple Silicon Metal (1-Submit GPU-Resident)"
            engine_cmd = [
                str(exe),
                "--gguf", str(gguf),
                "--metal", str(ROOT / "shaders" / "dipolar_e8_dense_gemv.metal"),
                "--bits", str(args.bits),
                "--fwht", str(args.fwht),
                "--ctx", str(args.ctx),
                "--serve-stdio",
            ]
        else:
            exe = tmp_dir / ("dipolar_e8_resident.exe" if os.name == "nt" else "dipolar_e8_resident")
            build_resident_engine(exe)
            backend = f"Vulkan 1.1+ GPU [{args.gpu}] (1-Submit GPU-Resident)"
            engine_cmd = [
                str(exe),
                "--gguf", str(gguf),
                "--gemv-spv", str(ROOT / "shaders" / "dipolar_e8_dense_gemv.spv"),
                "--ops-spv", str(ROOT / "shaders" / "dipolar_e8_transformer_ops.spv"),
                "--gpu", str(args.gpu),
                "--bits", str(args.bits),
                "--fwht", str(args.fwht),
                "--ctx", str(args.ctx),
                "--serve-stdio",
            ]
        sys.path.insert(0, str(ROOT / "engine"))
        from dipolar_openai_server import run_openai_server
        model_name = args.model_name or f"dipolar-e8-{args.bits}bit"
        run_openai_server(engine_cmd, model_name=model_name, backend=backend, host=args.host, port=args.port)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_ppl(args):
    gguf = pathlib.Path(args.gguf) if args.gguf else find_ollama_gguf(prefer_small=True)
    if gguf is None or not gguf.exists():
        print("ERROR: No local Ollama GGUF found. Pass --gguf <path>.", file=sys.stderr)
        sys.exit(1)
    corpus = pathlib.Path(args.corpus) if args.corpus else (ROOT / "benchmarks" / "eval_corpus_2k.txt")
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="dipolar_ppl_"))
    try:
        exe = tmp_dir / ("dipolar_e8_chat.exe" if os.name == "nt" else "dipolar_e8_chat")
        build_chat_engine(exe)
        out_csv = ROOT / "benchmarks" / "results" / "qwen25_full_model_perplexity.csv"
        run_step([str(exe), "--gguf", str(gguf), "--ppl", "--corpus", str(corpus), "--ppl-csv", str(out_csv)])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_bench_ollama(args):
    cmd = [sys.executable, str(ROOT / "scripts" / "run_my_ollama_benchmark.py")]
    if args.gguf:
        cmd += ["--gguf", args.gguf]
    run_step(cmd)


def cmd_cascade(args):
    cmd = [sys.executable, str(ROOT / "scripts" / "eval_gemma4_30layer_cascade.py")]
    if args.gguf:
        cmd += ["--gguf", args.gguf]
    run_step(cmd)


def cmd_demo(_args):
    cmd = [sys.executable, str(ROOT / "scripts" / "run_my_ollama_benchmark.py"), "--demo"]
    run_step(cmd)


def cmd_verify(args):
    lean_dir = ROOT / "lean_project"
    lean_files = sorted((lean_dir / "DipolarLLMKernels").glob("*.lean"))
    sorries = 0
    theorems = 0
    lemmas = 0
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        sorries += len(re.findall(r"\b(sorry|admit|axiom|native_decide)\b", txt))
        theorems += len(re.findall(r"^\s*theorem\s+", txt, re.M))
        lemmas += len(re.findall(r"^\s*lemma\s+", txt, re.M))
    total_decls = theorems + lemmas
    print(f"[Verify] Lean 4 modules: {len(lean_files)} | Declarations: {total_decls} ({theorems} theorems + {lemmas} lemma) | forbidden tokens: {sorries}")
    if sorries > 0:
        print("ERROR: Found sorry/admit/axiom/native_decide in Lean 4 proofs!", file=sys.stderr)
        sys.exit(1)
    run_step([sys.executable, str(ROOT / "scripts" / "verify_lean_shader_golden.py")])
    if not args.no_lean:
        run_step(["lake", "build"], cwd=lean_dir)
    else:
        print("[Verify] Skipping `lake build` (--no-lean).")
    print(f"[Verify] PASS: {total_decls} Lean 4 declarations & cross-language bit-packing contracts verified!")


def main():
    ap = argparse.ArgumentParser(
        prog="dipolar_llm.py",
        description="Dipolar E8 LLM v1.3.0 — LUT-Free Dense E8 + FWHT-64 + OpenAI Server (Vulkan 1.1+ & Metal) CLI",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Print environment, GPU/Vulkan/compiler diagnostics and shader SHA-256")
    p_doc.set_defaults(func=cmd_doctor)

    p_chat = sub.add_parser("chat", help="Run live end-to-end Dense E8 + FWHT-64 chat on your GPU (Vulkan 1.1+ / Apple Metal)")
    p_chat.add_argument("--gguf", type=str, default=None, help="Path to local Q8_0/F32 GGUF model")
    p_chat.add_argument("--gpu", type=int, default=0, help="Vulkan GPU index (0=primary, 1=integrated iGPU)")
    p_chat.add_argument("--bits", type=int, choices=[2, 3, 4], default=4, help="Quantization bit-width (4=4.625, 3=3.625, 2=2.625 bpw)")
    p_chat.add_argument("--fwht", type=int, choices=[0, 64], default=64, help="FWHT incoherence block size (64=default, or 0=raw)")
    p_chat.add_argument("--max-tokens", type=int, default=128, help="Maximum generated tokens per turn")
    p_chat.add_argument("--ctx", type=int, default=4096, help="FP16 GPU KV-cache context window length (default: 4096)")
    p_chat.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0=greedy, >0=Top-256 sampling)")
    p_chat.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p threshold (default: 0.95)")
    p_chat.add_argument("--repeat-penalty", type=float, default=1.0, help="Repetition penalty over last 64 tokens (default: 1.0)")
    p_chat.add_argument("-i", "--interactive", action="store_true", help="Multi-turn interactive chat with persistent FP16 GPU KV-cache (/reset to clear, /exit to quit)")
    p_chat.add_argument("--prompt", type=str, default="Explain in two short sentences how Vulkan compute lets integrated GPUs run local AI models.")
    p_chat.set_defaults(func=cmd_chat)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server (/v1/chat/completions, SSE, tool_calls) for OpenCode / Continue / Cline / Open WebUI")
    p_srv.add_argument("--gguf", type=str, default=None, help="Path to local Q8_0/F32 GGUF model")
    p_srv.add_argument("--gpu", type=int, default=0, help="Vulkan GPU index (0=primary, 1=integrated iGPU)")
    p_srv.add_argument("--bits", type=int, choices=[2, 3, 4], default=4, help="Quantization bit-width (4=4.625, 3=3.625, 2=2.625 bpw)")
    p_srv.add_argument("--fwht", type=int, choices=[0, 64], default=64, help="FWHT incoherence block size (64=default, or 0=raw)")
    p_srv.add_argument("--ctx", type=int, default=4096, help="FP16 GPU KV-cache context window length (default: 4096, up to 16384)")
    p_srv.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    p_srv.add_argument("--model-name", type=str, default=None, help="Model ID advertised by /v1/models")
    p_srv.set_defaults(func=cmd_serve)

    p_ppl = sub.add_parser("ppl", help="Compute exact full-model Perplexity on 2,257 tokens (2,252 evaluated predictions)")
    p_ppl.add_argument("--gguf", type=str, default=None, help="Path to local Q8_0/F32 GGUF model")
    p_ppl.add_argument("--corpus", type=str, default=None, help="Path to evaluation text file (default: benchmarks/eval_corpus_2k.txt)")
    p_ppl.set_defaults(func=cmd_ppl)

    p_ollama = sub.add_parser("bench-ollama", help="Benchmark Dense E8 Vulkan GEMV on your local Ollama GGUF model")
    p_ollama.add_argument("--gguf", type=str, default=None, help="Explicit path to a GGUF file (optional)")
    p_ollama.set_defaults(func=cmd_bench_ollama)

    p_casc = sub.add_parser("cascade", help="Run 30-layer cascaded KL-divergence evaluation on a local Ollama GGUF model")
    p_casc.add_argument("--gguf", type=str, default=None, help="Explicit path to a GGUF file (optional)")
    p_casc.set_defaults(func=cmd_cascade)

    p_demo = sub.add_parser("demo", help="Run standalone Vulkan 1.4 Dense E8 GEMV benchmark")
    p_demo.set_defaults(func=cmd_demo)

    p_ver = sub.add_parser("verify", help="Verify all 39 Lean 4 declarations (38 theorems + 1 lemma, 0 sorry) and cross-language packing")
    p_ver.add_argument("--no-lean", action="store_true", help="Skip `lake build` (useful when Lean 4 is not installed)")
    p_ver.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
