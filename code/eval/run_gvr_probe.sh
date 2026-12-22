#!/bin/bash
# 20261210: GVR mechanism probe runner — restart server at parallel 8, run gvr_probe.py.
set -u
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
LSRV=/home/ubuntu/llama.cpp/build/bin/llama-server
GGUF=/home/ubuntu/models/minicpm5-15b-a2.5b-gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
TAG=minicpm5-15b-a2.5b
cd /home/ubuntu
LOG=/home/ubuntu/bench/gvr_probe.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

note "KILL llama-server (restart at parallel 8)"
pkill -f "llama-[s]erver" 2>/dev/null; sleep 3; pkill -9 -f "llama-[s]erver" 2>/dev/null; sleep 2
nohup $LSRV -m "$GGUF" --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias "$TAG" --parallel 4 > /home/ubuntu/eng_gvr.log 2>&1 &

for i in $(seq 1 60); do
  curl -s --max-time 5 "http://localhost:8001/v1/models" 2>/dev/null | grep -q "$TAG" && break
  sleep 5
done
if ! curl -s "http://localhost:8001/v1/models" | grep -q "$TAG"; then note "ENGINE_FAILED"; exit 1; fi
note "ENGINE_READY (parallel 4)"

$PY /mnt/c/20260909_Repositories/20260909_Local_LLM/code/eval/gvr_probe.py \
  --port 8001 --model "$TAG" \
  --tasks bench/tasks/aime24.jsonl bench/tasks/aime25.jsonl \
  --n 8 --conc 4 --resume \
  --out /mnt/c/20260909_Repositories/20260909_Local_LLM/results/data_stats/20261210_gvr_probe_aime.json
note "GVR_PROBE_DONE"
