#!/bin/bash
# 20261210: MiniCPM5-15B-A2.5B AMC/AIME short bench — verify IMO/CMO gold-medal claim.
# Protocol mirrors run_math_suite_think.sh Phase2 (llama.cpp fleet):
#   llama-server port 8001, ctx 16384, KV q8_0, --jinja, reasoning-format none, parallel 4
#   bench.py --conc 4 --max-tokens 12288 --thinking --official-sampling
# Tasks: aime24 -> aime25 -> amc83 -> aime22_24. Skip-existing.
set -u
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
LSRV=/home/ubuntu/llama.cpp/build/bin/llama-server
GGUF=/home/ubuntu/models/minicpm5-15b-a2.5b-gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
TAG=minicpm5-15b-a2.5b
cd /home/ubuntu
LOG=/home/ubuntu/bench/minicpm5_amc_aime.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

note "KILL old llama-server"
pkill -f "llama-[s]erver" 2>/dev/null; sleep 3; pkill -9 -f "llama-[s]erver" 2>/dev/null; sleep 2

note "START llama-server (fleet protocol)"
nohup $LSRV -m "$GGUF" --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias "$TAG" --parallel 4 > /home/ubuntu/eng_minicpm5.log 2>&1 &

for i in $(seq 1 60); do
  curl -s --max-time 5 "http://localhost:8001/v1/models" 2>/dev/null | grep -q "$TAG" && break
  sleep 5
done
if ! curl -s "http://localhost:8001/v1/models" | grep -q "$TAG"; then note "ENGINE_FAILED"; exit 1; fi
note "ENGINE_READY"

for spec in aime24:20 aime25:20 amc83:25 aime22_24:40; do
  t=${spec%%:*}; est=${spec##*:}
  out="bench/results/r_${TAG}_${t}_think.json"
  if [ -f "$out" ]; then note "SKIP existing $t"; else
    note "RUN $t"
    $PY bench.py --port 8001 --model "$TAG" --tasks "bench/tasks/$t.jsonl" --out "$out" \
        --conc 4 --max-tokens 12288 --timeout 3600 --thinking --official-sampling
    note "DONE $t"
  fi
  [ -f "$out" ] && $PY -c "import json;d=json.load(open('$out'));print(f'RESULT $t acc={d.get(\"accuracy_strict\")} n={d.get(\"n\")}')" 2>/dev/null
done
note "ALL_DONE"
