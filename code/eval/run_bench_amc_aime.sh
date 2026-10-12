#!/bin/bash
# AMC83 + AIME22-24 benchmark suite (English task files: amc83_en / aime22_24_en).
# Protocol matches the README baseline table: non-thinking, greedy (temp=0).
# Run as root inside WSL:  bash /home/ubuntu/suite_amc_aime_en.sh
# Results: /home/ubuntu/bench/results/r_<tag>_amc83_en.json / r_<tag>_aime22_24_en.json

LOG=/home/ubuntu/bench/results/suite_amc_aime_en.log
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
TASKS=/home/ubuntu/bench/tasks
OUT=/home/ubuntu/bench/results
ORIG_VLLM_EXECS="ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve /home/ubuntu/models/opt-6.7b --gpu-memory-utilization 0.9 --max-model-len 2048 --enforce-eager"

exec > >(tee -a "$LOG") 2>&1
cd /home/ubuntu

say(){ echo "[$(date +%H:%M:%S)] $*"; }

swap_vllm(){
  local mp=$1
  systemctl stop llama 2>/dev/null
  systemctl stop vllm 2>/dev/null
  sleep 5
  sed -i "s|^ExecStart=.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve ${mp} --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager|" /etc/systemd/system/vllm.service
  systemctl daemon-reload
  systemctl start vllm
  for i in $(seq 1 90); do
    if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "$mp"; then
      say "VLLM_READY $mp"; return 0
    fi
    sleep 8
  done
  say "VLLM_TIMEOUT $mp"; return 1
}

bench(){
  local tag=$1 port=$2 model=$3 conc=$4 timeout=$5
  say "BENCH_START $tag amc83_en"
  runuser -u ubuntu -- "$PY" bench.py --port "$port" --model "$model" \
    --tasks "$TASKS/amc83_en.jsonl" --out "$OUT/r_${tag}_amc83_en.json" \
    --conc "$conc" --max-tokens 4096 --timeout "$timeout" || say "BENCH_FAIL $tag amc83_en"
  say "BENCH_START $tag aime22_24_en"
  runuser -u ubuntu -- "$PY" bench.py --port "$port" --model "$model" \
    --tasks "$TASKS/aime22_24_en.jsonl" --out "$OUT/r_${tag}_aime22_24_en.json" \
    --conc "$conc" --max-tokens 4096 --timeout "$timeout" || say "BENCH_FAIL $tag aime22_24_en"
}

say "===== SUITE START (amc83_en 83 + aime22_24_en 90, non-thinking greedy) ====="

swap_vllm /home/ubuntu/models/qwen3.5-4b    && bench 354b 8000 /home/ubuntu/models/qwen3.5-4b 8 420
swap_vllm /home/ubuntu/models/qwen3-8b-awq  && bench 8b   8000 /home/ubuntu/models/qwen3-8b-awq 8 420
swap_vllm /home/ubuntu/models/qwen3-14b-awq && bench 14b  8000 /home/ubuntu/models/qwen3-14b-awq 8 420

# llama.cpp route: Qwen3.8-27B GGUF IQ3_XXS (conc 4 = server slot limit)
systemctl stop vllm 2>/dev/null
sleep 5
systemctl start llama
llama_ok=1
for i in $(seq 1 90); do
  if curl -s --max-time 5 http://localhost:8001/v1/models 2>/dev/null | grep -q qwen3.8; then
    say "LLAMA_READY"; llama_ok=0; break
  fi
  sleep 8
done
[ "$llama_ok" -eq 0 ] && bench 3827 8001 qwen3.8-27b 4 900 || say "LLAMA_TIMEOUT"

# restore original service state (vllm serving opt-6.7b, llama stopped)
systemctl stop llama 2>/dev/null
sleep 3
sed -i "s|^ExecStart=.*|${ORIG_VLLM_EXECS}|" /etc/systemd/system/vllm.service
systemctl daemon-reload
systemctl start vllm
say "===== SUITE DONE ====="
