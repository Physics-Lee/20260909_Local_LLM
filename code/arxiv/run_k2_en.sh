#!/bin/bash
# K2-Horizon-7B NF4 English subsets
cd /home/ubuntu
P=/home/ubuntu/miniconda3/envs/vllm/bin/python
$P bench_transformers2.py /home/ubuntu/models/k2-horizon-7b nf4 en k2nf4 > /home/ubuntu/k2_en_bench.log 2>&1
echo K2_EN_EXITED
grep -E 'DONE' /home/ubuntu/k2_en_bench.log | tail -4
