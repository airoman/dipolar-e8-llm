#!/usr/bin/env bash
# Dipolar E8 LLM v1.2.0 — Android Termux (ARM64, Zero-Root) 1-Submit/Token GPU-Resident Vulkan 1.1+ Build Script
# Uses the fast Scenario B GPU-resident engine (engine/dipolar_e8_resident_cli.cpp) — same engine as the Android APK!
#
# Usage (inside Termux on Android):
#   pkg update && pkg install -y git clang vulkan-headers vulkan-loader-android
#   bash scripts/build_android_termux.sh [path/to/model-q8_0.gguf]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/dipolar_e8_resident_android"

echo "[Android Vulkan] Compiling Scenario B 1-Submit/Token GPU-Resident engine (C++20, Vulkan 1.1+)..."
clang++ -O3 -std=c++20 -pthread \
    "${ROOT}/engine/dipolar_e8_resident_cli.cpp" \
    -lvulkan -o "${OUT}"

echo "[Android Vulkan] Running deterministic binary --selftest (FWHT-64 + Dense E8)..."
"${OUT}" --selftest

if [[ $# -ge 1 && -f "$1" ]]; then
    GGUF="$1"
    echo "[Android Vulkan] Running live 1-Submit/Token Dense E8 + FWHT-64 chat (4.625 bpw, 0 B LUT)..."
    "${OUT}" --gguf "${GGUF}" \
        --gemv-spv "${ROOT}/shaders/dipolar_e8_dense_gemv.spv" \
        --ops-spv  "${ROOT}/shaders/dipolar_e8_transformer_ops.spv" \
        --gpu 0 --bits 4 --fwht 64 --max-tokens 64 \
        --prompt "Explain in two short sentences how Vulkan compute lets Android phones run local LLMs."
else
    echo ""
    echo "[Android Vulkan] Build & selftest PASSED! To run live GPU-resident chat, pass a Q8_0/F32 GGUF model:"
    echo "  ./dipolar_e8_resident_android --gguf <model-q8_0.gguf> --gemv-spv shaders/dipolar_e8_dense_gemv.spv --ops-spv shaders/dipolar_e8_transformer_ops.spv --bits 4 --fwht 64"
fi
