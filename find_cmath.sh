#!/bin/bash
for repo in "yiyan-ai/CMATH" "far2010/CMATH" "opencompass/CMATH" "TIGER-Lab/MathInstruct" "hendrycks/competition_math"; do
  R=$(curl -s --max-time 15 "https://hf-mirror.com/api/datasets/$repo/tree/main" | head -c 120)
  echo "== $repo => ${R:0:110}"
done
