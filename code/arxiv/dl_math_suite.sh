#!/bin/bash
# 2026-09-29 数学小模型套件下载（8 个）：vLLM 路线 5 个（safetensors）+ llama.cpp 路线 3 个（GGUF Q4）
# 在 WSL 内运行：bash dl_math_suite.sh ；日志：tail -f ~/dl_math_suite.log
# 全部走 hf-mirror（ModelScope SDK 在本机 DNS 解析 CDN 会挂起，实测 hf-mirror ~7MB/s）
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_PROGRESS_BARS=1
PY=~/miniconda3/envs/vllm/bin/python
HFD=~/miniconda3/envs/vllm/bin/hf
MD=~/models
LOG=~/dl_math_suite.log
exec >>"$LOG" 2>&1

note() { echo "=== [$(date '+%F %T')] $* ==="; }

hf_snap() { # <repo> <localdir> <tag>
  local repo=$1 dir=$2 tag=$3 i out
  for i in $(seq 1 30); do
    note "$tag attempt $i"
    out=$($HFD download "$repo" --local-dir "$dir" 2>&1 | tail -1)
    echo "$out"
    case "$out" in *"$dir"*) note "$tag OK"; return 0;; esac
    sleep 10
  done
  note "$tag FAILED"; return 1
}

gguf_get() { # <repo> <gguf文件名> <localdir> <tag>  —— 用 hf download --include 拉单文件
  # 注：不能用 curl -C - 直连 resolve 链接，断点续传会生成稀疏全尺寸文件导致 416 死循环
  local repo=$1 f=$2 dir=$3 tag=$4 i out
  for i in $(seq 1 30); do
    note "$tag attempt $i"
    out=$($HFD download "$repo" --include "$f" --local-dir "$dir" 2>&1 | tail -1)
    echo "$out"
    case "$out" in *"$dir"*) note "$tag OK"; return 0;; esac
    sleep 10
  done
  note "$tag FAILED"; return 1
}

note "DL_MATH_SUITE START"

# ---------- vLLM 路线（safetensors）----------
hf_snap  "Qwen/Qwen3-4B-Thinking-2507"            "$MD/qwen3-4b-thinking-2507"   QWEN4BT
hf_snap  "glenic/DeepSeek-R1-0528-Qwen3-8B-AWQ"   "$MD/r1-0528-qwen3-8b-awq"     R1AWQ
hf_snap  "POLARIS-Project/Polaris-4B-Preview"     "$MD/polaris-4b-preview"       POLARIS
hf_snap  "steadyflow/Phi-4-reasoning-plus-AWQ"    "$MD/phi-4-reasoning-plus-awq" PHIAWQ
hf_snap  "agentica-org/DeepScaleR-1.5B-Preview"   "$MD/deepscaler-1.5b"          DEEPSCALER

# ---------- llama.cpp 路线（GGUF，单文件 --include 拉取）----------
gguf_get "mradermacher/OpenMath-Nemotron-14B-i1-GGUF"        "OpenMath-Nemotron-14B.i1-Q4_K_M.gguf"     "$MD/openmath-nemotron-14b-gguf"     OPENMATH
gguf_get "bartowski/Skywork_Skywork-OR1-Math-7B-GGUF"        "Skywork_Skywork-OR1-Math-7B-Q4_K_M.gguf"  "$MD/skywork-or1-math-7b-gguf"       SKYWORK
gguf_get "lmstudio-community/AceReason-Nemotron-1.1-7B-GGUF" "AceReason-Nemotron-1.1-7B-Q4_K_M.gguf"    "$MD/acereason-nemotron-1.1-7b-gguf" ACEREASON

# ---------- 校验与汇总 ----------
note "CONFIG CHECK (vLLM 路线)"
for d in qwen3-4b-thinking-2507 r1-0528-qwen3-8b-awq polaris-4b-preview phi-4-reasoning-plus-awq deepscaler-1.5b; do
  echo "--- $d"
  grep -o '"architectures": *\[[^]]*\]' "$MD/$d/config.json" 2>/dev/null
  grep -o '"quant_method": *"[^"]*"' "$MD/$d/config.json" 2>/dev/null
  ls "$MD/$d" | grep -c safetensors | xargs echo "safetensors files:"
done
note "SIZES"
du -sh "$MD"/qwen3-4b-thinking-2507 "$MD"/r1-0528-qwen3-8b-awq "$MD"/polaris-4b-preview \
      "$MD"/phi-4-reasoning-plus-awq "$MD"/deepscaler-1.5b "$MD"/openmath-nemotron-14b-gguf \
      "$MD"/skywork-or1-math-7b-gguf "$MD"/acereason-nemotron-1.1-7b-gguf 2>/dev/null
note "ALL_DONE"
