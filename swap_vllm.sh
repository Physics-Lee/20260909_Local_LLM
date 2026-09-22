#!/bin/bash
# Swap vLLM model. Usage: bash swap_vllm.sh <model-dir-name>
set -e
MP="/home/ubuntu/models/$1"
systemctl stop vllm
sed -i "s|ExecStart=.*vllm serve.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve $MP --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8|" /etc/systemd/system/vllm.service
systemctl daemon-reload
systemctl start vllm
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "$1"; then echo VLLM_READY; exit 0; fi
  sleep 8
done
echo SWAP_FAILED
