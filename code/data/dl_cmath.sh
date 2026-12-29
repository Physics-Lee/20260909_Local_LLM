#!/bin/bash
C="${BENCH_HOME:-$HOME/bench}/raw/cmath"   # WSL side; override BENCH_HOME to relocate
for i in $(seq 1 20); do
  OUT=$(~/miniconda3/envs/vllm/bin/modelscope download --dataset evalscope/cmath --local_dir "$C" 2>&1 | tail -1)
  echo "attempt $i: $OUT"
  if ls "$C"/*.jsonl >/dev/null 2>&1 || ls "$C"/*.json >/dev/null 2>&1; then
    echo CMATH_OK; ls -la "$C"/; exit 0
  fi
  sleep 5
done
echo CMATH_FAIL; ls -la "$C"/ 2>/dev/null
