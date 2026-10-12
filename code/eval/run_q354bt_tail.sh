#!/bin/bash
# q354bt 补跑 cmath300 + gsm8k300（思考口径同全套；主套件因时间上限跳过这两个）
set -u
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export VLLM_USE_V2_MODEL_RUNNER=0
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
VLLM=/home/ubuntu/miniconda3/envs/vllm/bin/vllm
DIR=/home/ubuntu/models/qwen3.5-4b
PIDF=/home/ubuntu/my_engine.pid
cd /home/ubuntu
exec >>/home/ubuntu/bench/suite_math_think.log 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

pkill -f "vllm [s]erve" 2>/dev/null; sleep 4; pkill -9 -f "vllm [s]erve" 2>/dev/null; sleep 3
( while :; do
    for p in $(pgrep -f "vllm [s]erve"); do
      cl=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
      case "$cl" in *"$DIR"*) ;; *) kill -9 "$p" 2>/dev/null ;; esac
    done
    sleep 4
  done ) &
WD=$!
nohup $VLLM serve "$DIR" --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8 --port 8000 > /home/ubuntu/eng_q354bt.log 2>&1 &
echo $! > $PIDF
for i in $(seq 1 60); do
  curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q qwen3.5-4b && { note "q354bt_tail READY"; break; }
  sleep 10
done
$PY bench.py --port 8000 --model "$DIR" --tasks bench/tasks/cmath300.jsonl --out bench/results/r_q354bt_cmath300_think.json --conc 16 --max-tokens 10240 --timeout 3600 --thinking --official-sampling
note "cmath300 DONE"
$PY bench.py --port 8000 --model "$DIR" --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_q354bt_gsm8k300_think.json --conc 16 --max-tokens 10240 --timeout 3600 --thinking --official-sampling
note "gsm8k300 DONE"
kill $WD 2>/dev/null
pkill -f "vllm [s]erve" 2>/dev/null; sleep 4; pkill -9 -f "vllm [s]erve" 2>/dev/null
rm -f $PIDF
note "Q354BT_TAIL_ALL_DONE"
