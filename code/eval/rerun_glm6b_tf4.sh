#!/bin/bash
# Final glm6b rerun: chatglm3-6b is incompatible with transformers 5.x remote-code
# APIs (config.num_hidden_layers, all_tied_weights_keys, ...) — three patch layers
# confirmed whack-a-mole. Solution: dedicated venv /home/ubuntu/tf4-venv with
# transformers 4.46.3 shadowing the vllm env (torch/bnb shared), where the legacy
# remote code loads and generates correctly (probe verified: 17*23 -> 391).
# Run as root in WSL:  bash /home/ubuntu/rerun_glm6b_tf4.sh

PY=/home/ubuntu/tf4-venv/bin/python
TFSCRIPT=/home/ubuntu/bench_transformers_task.py
TASKS=/home/ubuntu/bench/tasks
OUT=/home/ubuntu/bench/results

cd /home/ubuntu
say(){ echo "[$(date +%H:%M:%S)] $*"; }

systemctl stop llama 2>/dev/null
systemctl stop vllm 2>/dev/null
sleep 8

say "TF_START glm6b amc83_en (tf4-venv)"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/chatglm3-6b nf4 \
  "$TASKS/amc83_en.jsonl" "$OUT/r_glm6b_amc83_en.json" --max-new 4096 --tag glm6b \
  || say "TF_FAIL glm6b amc83_en"
say "TF_START glm6b aime22_24_en (tf4-venv)"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/chatglm3-6b nf4 \
  "$TASKS/aime22_24_en.jsonl" "$OUT/r_glm6b_aime22_24_en.json" --max-new 4096 --tag glm6b \
  || say "TF_FAIL glm6b aime22_24_en"

# restore service state (vllm=opt-6.7b, llama stopped)
systemctl start vllm
say "GLM6B_RERUN_DONE"
