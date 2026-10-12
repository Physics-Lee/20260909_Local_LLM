#!/bin/bash
# Phase A-E: opt zh / 3.5-4b en / 8b en / 14b en / opt en
SV=/etc/systemd/system/vllm.service
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
cd /home/ubuntu

swap() { # $1=model dir, $2=ctx, $3=extra
  systemctl stop vllm
  sed -i "s|ExecStart=.*vllm serve.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve /home/ubuntu/models/$1 --gpu-memory-utilization 0.9 --max-model-len $2 --enforce-eager $3|" $SV
  systemctl daemon-reload
  systemctl start vllm
  for i in $(seq 1 40); do
    if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "$(basename $1)"; then echo "READY $1"; return 0; fi
    sleep 8
  done
  echo "SWAP_FAILED $1"; return 1
}

suite() { # $1=tag, $2=lang suffix, $3=model path, extra bench args in $4+
  local tag=$1 suf=$2 mp=$3; shift 3
  $P bench.py --port 8000 --model "$mp" --tasks bench/gsm8k300$suf.jsonl --out bench/results/r_${tag}_gsm$suf.json    "$@" --conc 16
  $P bench.py --port 8000 --model "$mp" --tasks bench/math250$suf.jsonl  --out bench/results/r_${tag}_math$suf.json   "$@" --conc 16
  $P bench.py --port 8000 --model "$mp" --tasks bench/raw/cmath300$suf.jsonl --out bench/results/r_${tag}_cmath$suf.json  "$@" --conc 16
  $P bench.py --port 8000 --model "$mp" --tasks bench/aime24$suf.jsonl   --out bench/results/r_${tag}_aime24$suf.json --conc 8
  $P bench.py --port 8000 --model "$mp" --tasks bench/aime25$suf.jsonl   --out bench/results/r_${tag}_aime25$suf.json --conc 8
  echo "SUITE_DONE $tag$suf"
}

# Phase A: opt-6.7b zh (completions, 2048 ctx)
swap opt-6.7b 2048 ""
suite opt6b "" /home/ubuntu/models/opt-6.7b --completions --max-tokens 600

# Phase B: qwen3.5-4b en
swap qwen3.5-4b 16384 "--kv-cache-dtype fp8"
suite 354b _en /home/ubuntu/models/qwen3.5-4b --max-tokens 16000

# Phase C: qwen3-8b-awq en
swap qwen3-8b-awq 16384 ""
suite 8b _en /home/ubuntu/models/qwen3-8b-awq --max-tokens 8000

# Phase D: qwen3-14b-awq en
swap qwen3-14b-awq 16384 ""
suite 14b _en /home/ubuntu/models/qwen3-14b-awq --max-tokens 8000

# Phase E: opt-6.7b en
swap opt-6.7b 2048 ""
suite opt6b _en /home/ubuntu/models/opt-6.7b --completions --max-tokens 600

echo PHASE_AE_ALL_DONE
