#!/bin/bash
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q chatglm; then echo VLLM_READY; break; fi
  if ! systemctl is-active --quiet vllm; then echo DEAD; exit 1; fi
  sleep 8
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench.py --port 8000 --model /home/ubuntu/models/chatglm3-6b --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_glm6b_gsm.json    --conc 16 --max-tokens 1536
$P bench.py --port 8000 --model /home/ubuntu/models/chatglm3-6b --tasks bench/tasks/math250.jsonl  --out bench/results/r_glm6b_math.json   --conc 16 --max-tokens 3072
$P bench.py --port 8000 --model /home/ubuntu/models/chatglm3-6b --tasks bench/tasks/cmath300.jsonl --out bench/results/r_glm6b_cmath.json  --conc 16 --max-tokens 1024
$P bench.py --port 8000 --model /home/ubuntu/models/chatglm3-6b --tasks bench/tasks/aime24.jsonl   --out bench/results/r_glm6b_aime24.json --conc 8  --max-tokens 4096
$P bench.py --port 8000 --model /home/ubuntu/models/chatglm3-6b --tasks bench/tasks/aime25.jsonl   --out bench/results/r_glm6b_aime25.json --conc 8  --max-tokens 4096
echo ALL_GLM6B_DONE
