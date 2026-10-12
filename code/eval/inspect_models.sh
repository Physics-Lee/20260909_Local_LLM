#!/bin/bash
# Inspect untested models: architecture, size, historical run evidence
for m in qwen3-4b chatglm3-6b opt-6.7b k2-horizon-7b qwen3.5-9b qwen3.8-27b-awq qwen3.5-35b-a3b-gptq; do
  d=/home/ubuntu/models/$m
  echo "=== $m ($(du -sh $d 2>/dev/null | cut -f1)) ==="
  python3 - "$d" <<'EOF'
import json, sys, os
d = sys.argv[1]
cfg = os.path.join(d, "config.json")
try:
    c = json.load(open(cfg))
    keys = ["architectures", "model_type", "torch_dtype", "quantization_config"]
    print({k: (list(c[k].keys()) if k == "quantization_config" else c.get(k)) for k in keys if k in c})
except Exception as e:
    print("config error:", e)
EOF
done
echo "=== tf_results ==="
ls -la /home/ubuntu/bench/results/tf_results/ 2>/dev/null
echo "=== k2_results ==="
ls /home/ubuntu/bench/results/k2_results/ 2>/dev/null | head
echo "=== transformers version (vllm env) ==="
/home/ubuntu/miniconda3/envs/vllm/bin/python -c "import transformers; print(transformers.__version__)"
