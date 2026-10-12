#!/bin/bash
TAG=$1
MP=$2
for i in $(seq 1 40); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "$TAG"; then echo READY; break; fi
  sleep 10
done
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench.py --port 8000 --model "$MP" --tasks bench/tasks/cmath300.jsonl --out bench/results/r_${TAG}_cmath.json --conc 16 --max-tokens 1024 --timeout 600
echo CMATH_${TAG}_DONE
