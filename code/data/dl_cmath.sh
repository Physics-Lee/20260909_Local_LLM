#!/bin/bash
for i in $(seq 1 20); do
  OUT=$(~/miniconda3/envs/vllm/bin/modelscope download --dataset evalscope/cmath --local_dir /home/ubuntu/bench/raw/cmath 2>&1 | tail -1)
  echo "attempt $i: $OUT"
  if ls /home/ubuntu/bench/raw/cmath/*.jsonl >/dev/null 2>&1 || ls /home/ubuntu/bench/raw/cmath/*.json >/dev/null 2>&1; then
    echo CMATH_OK; ls -la /home/ubuntu/bench/raw/cmath/; exit 0
  fi
  sleep 5
done
echo CMATH_FAIL; ls -la /home/ubuntu/bench/raw/cmath/ 2>/dev/null
