#!/bin/bash
# Extended AMC83 + AIME22-24 suite (English task files), covering the models the
# first suite (run_bench_amc_aime.sh) left out. OPT-6.7b excluded on request.
#   vLLM route:        qwen3-4b
#   transformers NF4:  qwen3.5-9b, k2-horizon-7b, chatglm3-6b
# Run as root inside WSL:  bash /home/ubuntu/suite_amc_aime_ext.sh

LOG=/home/ubuntu/bench/results/suite_amc_aime_ext.log
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
TASKS=/home/ubuntu/bench/tasks
OUT=/home/ubuntu/bench/results
TFSCRIPT=/home/ubuntu/bench_transformers_task.py
ORIG_VLLM_EXECS="ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve /home/ubuntu/models/opt-6.7b --gpu-memory-utilization 0.9 --max-model-len 2048 --enforce-eager"

exec > >(tee -a "$LOG") 2>&1
cd /home/ubuntu

say(){ echo "[$(date +%H:%M:%S)] $*"; }

swap_vllm(){
  local mp=$1 flags=$2
  systemctl stop llama 2>/dev/null
  systemctl stop vllm 2>/dev/null
  sleep 5
  sed -i "s|^ExecStart=.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve ${mp} ${flags}|" /etc/systemd/system/vllm.service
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

api_bench(){  # tag port model
  local tag=$1 port=$2 model=$3
  say "BENCH_START $tag amc83_en"
  runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" bench.py --port "$port" --model "$model" \
    --tasks "$TASKS/amc83_en.jsonl" --out "$OUT/r_${tag}_amc83_en.json" \
    --conc 8 --max-tokens 4096 || say "BENCH_FAIL $tag amc83_en"
  say "BENCH_START $tag aime22_24_en"
  runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" bench.py --port "$port" --model "$model" \
    --tasks "$TASKS/aime22_24_en.jsonl" --out "$OUT/r_${tag}_aime22_24_en.json" \
    --conc 8 --max-tokens 4096 || say "BENCH_FAIL $tag aime22_24_en"
}

tf_bench(){  # model_dir tag
  local md=$1 tag=$2
  say "TF_START $tag amc83_en"
  runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" "$md" nf4 \
    "$TASKS/amc83_en.jsonl" "$OUT/r_${tag}_amc83_en.json" --max-new 4096 --tag "$tag" \
    || say "TF_FAIL $tag amc83_en"
  say "TF_START $tag aime22_24_en"
  runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" "$md" nf4 \
    "$TASKS/aime22_24_en.jsonl" "$OUT/r_${tag}_aime22_24_en.json" --max-new 4096 --tag "$tag" \
    || say "TF_FAIL $tag aime22_24_en"
}

say "===== EXT SUITE START (q3_4b vLLM; q35_9b/k2/glm6b NF4) ====="

# --- leg 1: qwen3-4b via vLLM ---
swap_vllm /home/ubuntu/models/qwen3-4b "--gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager" \
  && api_bench q3_4b 8000 /home/ubuntu/models/qwen3-4b

# --- leg 2: transformers NF4 (needs the GPU exclusively) ---
systemctl stop llama 2>/dev/null
systemctl stop vllm 2>/dev/null
sleep 8
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# 9B smoke first: 2 items, short gen, sample heads printed to log for inspection
say "SMOKE_START q35_9b"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/qwen3.5-9b nf4 \
  "$TASKS/amc83_en.jsonl" /tmp/smoke_q35_9b.json --max-new 512 --n 2 --tag 9b_smoke \
  || say "SMOKE_FAIL q35_9b"
say "SMOKE_DONE q35_9b"

tf_bench /home/ubuntu/models/qwen3.5-9b q35_9b
tf_bench /home/ubuntu/models/k2-horizon-7b k2nf4
tf_bench /home/ubuntu/models/chatglm3-6b glm6b

# --- restore original service state ---
systemctl stop llama 2>/dev/null
sleep 3
sed -i "s|^ExecStart=.*|${ORIG_VLLM_EXECS}|" /etc/systemd/system/vllm.service
systemctl daemon-reload
systemctl start vllm
say "===== EXT SUITE DONE ====="
