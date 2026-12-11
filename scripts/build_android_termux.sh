#!/usr/bin/env bash
# Dipolar E8 LLM v1.1.0 — Android Termux (ARM64, Zero-Root) Vulkan 1.1+ Build & Run Script
# Works on Snapdragon Adreno (740/750/830/840), ARM Mali / Immortalis, and Samsung Exynos Xclipse.
#
# Usage (inside Termux on Android):
#   pkg update && pkg install -y git clang vulkan-headers vulkan-loader-android
#   bash scripts/build_android_termux.sh [path/to/qwen2.5-0.5b-instruct-q8_0.gguf]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/dipolar_e8_chat_android"

echo "[Android Vulkan] Compiling engine/dipolar_e8_chat_vulkan.cpp (C++20, std::thread, Vulkan 1.1+)..."
clang++ -O3 -std=c++20 -pthread \
    "${ROOT}/engine/dipolar_e8_chat_vulkan.cpp" \
    -lvulkan -o "${OUT}"

echo "[Android Vulkan] Running deterministic binary --selftest (FWHT-64 + Dense E8)..."
"${OUT}" --selftest

echo "[Android Vulkan] Detecting mobile Vulkan GPU(s)..."
"${OUT}" --list-gpus || true

if [[ $# -ge 1 && -f "$1" ]]; then
    GGUF="$1"
    echo "[Android Vulkan] Running live Dense E8 + FWHT-64 chat on mobile GPU (4.625 bpw, 0 B LUT)..."
    "${OUT}" --gguf "${GGUF}" --spv "${ROOT}/shaders/dipolar_e8_dense_gemv.spv" \
        --gpu 0 --bits 4 --fwht 64 --max-tokens 48 \
        --prompt "Explain in two short sentences how Vulkan compute lets Android phones run local LLMs."
else
    echo ""
    echo "[Android Vulkan] Build & selftest PASSED! To run live chat, pass a Q8_0 GGUF model:"
    echo "  ./dipolar_e8_chat_android --gguf <model-q8_0.gguf> --spv shaders/dipolar_e8_dense_gemv.spv --bits 4 --fwht 64"
fi
