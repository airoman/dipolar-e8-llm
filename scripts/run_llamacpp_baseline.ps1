#!/usr/bin/env pwsh
<#
  Reproducible External Mainline llama.cpp Perplexity Baseline Script (dipolar-e8-llm v1.2.0)

  Quantizes a local Q8_0 Qwen2.5-0.5B-Instruct GGUF using mainline `llama-quantize.exe`
  (bundled with Ollama or built from ggml-org/llama.cpp) into real Q4_K_M, Q4_0 (--pure),
  Q3_K_M, IQ3_XXS, and Q2_K GGUFs, dequantizes each back to F32 via `llama-quantize`,
  and evaluates exact Perplexity on the identical 2,257-token (2,252 evaluated predictions)
  corpus `benchmarks/eval_corpus_2k.txt` through the identical tokenizer & forward pass.

  Usage:
    pwsh scripts/run_llamacpp_baseline.ps1 -SrcGguf <path-to-q8_0.gguf> -LlamaQuantize <path-to-llama-quantize.exe>
#>
param(
    [string]$SrcGguf = "",
    [string]$LlamaQuantize = "$env:LOCALAPPDATA\Programs\Ollama\lib\ollama\llama-quantize.exe",
    [string]$EngineExe = ""
)

$ErrorActionPreference = "Continue"
$Root = (Resolve-Path "$PSScriptRoot\..").Path
$Corpus = Join-Path $Root "benchmarks\eval_corpus_2k.txt"
$OutCsv = Join-Path $Root "benchmarks\results\qwen25_llamacpp_external_ppl.csv"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) "dipolar_llamacpp_baseline"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

$CorpusSha = (Get-FileHash -Algorithm SHA256 $Corpus).Hash.ToLower()
Write-Host "[Provenance] Corpus: $Corpus | SHA-256: $CorpusSha"
Write-Host "[Provenance] llama-quantize: $LlamaQuantize"

if (-not $SrcGguf) {
    $SrcGguf = (Get-ChildItem "$HOME\.ollama\models\blobs" | Where-Object { $_.Length -gt 500MB -and $_.Length -lt 600MB } | Select-Object -First 1).FullName
}
if (-not (Test-Path $SrcGguf)) { throw "Missing Q8_0 source GGUF. Pass -SrcGguf <path>." }
if (-not (Test-Path $LlamaQuantize)) { throw "Missing llama-quantize binary. Pass -LlamaQuantize <path>." }

if (-not $EngineExe) {
    $EngineExe = Join-Path $TmpDir "dipolar_ppl_eval.exe"
    $vk = $env:VULKAN_SDK
    & g++ -O3 -fopenmp -std=c++20 "-I$vk\Include" (Join-Path $Root "engine\dipolar_e8_chat_vulkan.cpp") "$vk\Lib\vulkan-1.lib" -o $EngineExe
}

"model,method,pure,file_mb,tokens,nll,perplexity" | Set-Content $OutCsv
$cases = @(
    @{ name="llama.cpp_Q4_K_M";    type="Q4_K_M";  pure=$false },
    @{ name="llama.cpp_Q4_0_pure"; type="Q4_0";    pure=$true  },
    @{ name="llama.cpp_Q3_K_M";    type="Q3_K_M";  pure=$false },
    @{ name="llama.cpp_IQ3_XXS";   type="IQ3_XXS"; pure=$false },
    @{ name="llama.cpp_Q2_K";      type="Q2_K";    pure=$false }
)

foreach ($c in $cases) {
    $qFile   = Join-Path $TmpDir "$($c.name).gguf"
    $f32File = Join-Path $TmpDir "$($c.name)_f32.gguf"
    $argsQ = @("--allow-requantize", "--token-embedding-type", "Q8_0")
    if ($c.pure) { $argsQ += "--pure" }
    $argsQ += @($SrcGguf, $qFile, $c.type, "8")
    & $LlamaQuantize @argsQ *> $null
    $mb = [math]::Round((Get-Item $qFile).Length / 1MB, 2)
    & $LlamaQuantize --allow-requantize $qFile $f32File F32 8 *> $null
    $tmpCsv = Join-Path $TmpDir "tmp_ppl.csv"
    & $EngineExe --gguf $f32File --ppl-fp32-only --corpus $Corpus --ppl-csv $tmpCsv *> $null
    $parts = (Get-Content $tmpCsv | Select-Object -Skip 1 -First 1) -split ","
    Write-Host ("  {0,-20} | pure={1,-5} | {2,6} MB | Toks={3} | NLL={4} | PPL={5}" -f $c.name, $c.pure, $mb, $parts[3], $parts[4], $parts[5])
    "Qwen2.5-0.5B-Instruct,$($c.name),$($c.pure),$mb,$($parts[3]),$($parts[4]),$($parts[5])" | Add-Content $OutCsv
    Remove-Item -Force $f32File -ErrorAction SilentlyContinue
}
Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
Write-Host "[Done] Wrote $OutCsv"
