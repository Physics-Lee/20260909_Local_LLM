#!/bin/bash
# $1 = model dir name (e.g. qwen3-8b-awq), $2 = short tag (e.g. 8b)
set -e
MP="/home/ubuntu/models/$1"
sudo systemctl stop vllm
sudo sed -i "s|ExecStart=.*vllm serve.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve $MP --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager|" /etc/systemd/system/vllm.service
sudo systemctl daemon-reload
sudo systemctl start vllm
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "$1"; then echo VLLM_READY; break; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
M="$MP"
$P bench.py --port 8000 --model "$M" --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_$2_gsm.json    --conc 16 --max-tokens 1536
$P bench.py --port 8000 --model "$M" --tasks bench/tasks/math250.jsonl  --out bench/results/r_$2_math.json   --conc 16 --max-tokens 3072
$P bench.py --port 8000 --model "$M" --tasks bench/tasks/aime24.jsonl   --out bench/results/r_$2_aime24.json --conc 8  --max-tokens 4096
$P bench.py --port 8000 --model "$M" --tasks bench/tasks/aime25.jsonl   --out bench/results/r_$2_aime25.json --conc 8  --max-tokens 4096
echo ALL_${2}_DONE
