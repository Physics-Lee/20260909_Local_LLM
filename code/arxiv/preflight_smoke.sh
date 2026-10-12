#!/bin/bash
# 预检 v2：看门狗压制 systemd 重启的引擎 → 自拉 R1-0528-8B-AWQ → 思考冒烟 → 清理
set -u
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export VLLM_USE_V2_MODEL_RUNNER=0
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
DIR=/home/ubuntu/models/r1-0528-qwen3-8b-awq
LOG=/home/ubuntu/preflight_vllm.log
PIDF=/home/ubuntu/my_engine.pid

echo "--- kill all engines ---"
pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null; sleep 5
pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null; sleep 3

echo "--- start watchdog ---"
( while :; do
    for p in $(pgrep -f "vllm [s]erve"; pgrep -f "llama-[s]erver"); do
      [ "$p" = "$(cat $PIDF 2>/dev/null)" ] || kill -9 "$p" 2>/dev/null
    done
    sleep 4
  done ) &
WD=$!
echo "watchdog pid $WD"

echo "--- start my engine ---"
rm -f $PIDF
nohup /home/ubuntu/miniconda3/envs/vllm/bin/vllm serve "$DIR" --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8 --port 8000 > "$LOG" 2>&1 &
echo $! > $PIDF
echo "my engine pid $(cat $PIDF)"

ok=0
for i in $(seq 1 50); do
  sleep 10
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q r1-0528; then echo "READY after $((i*10))s"; ok=1; break; fi
done
curl -s --max-time 5 http://localhost:8000/v1/models | head -c 200; echo

if [ "$ok" = 1 ]; then
  echo "--- thinking smoke ---"
  curl -s --max-time 420 http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
   -d "{\"model\":\"$DIR\",\"messages\":[{\"role\":\"user\",\"content\":\"计算 17*23，一步步推理，最终答案放在 \\\\boxed{} 中。\"}],\"max_tokens\":2048,\"temperature\":1.0,\"top_p\":0.95,\"chat_template_kwargs\":{\"enable_thinking\":true}}" | head -c 700
  echo
fi

echo "--- cleanup ---"
kill $WD 2>/dev/null
pkill -f "vllm [s]erve" 2>/dev/null; sleep 3; pkill -9 -f "vllm [s]erve" 2>/dev/null
rm -f $PIDF
echo preflight_end
