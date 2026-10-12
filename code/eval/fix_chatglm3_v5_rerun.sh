#!/bin/bash
# Hotfix: chatglm3-6b remote code breaks on transformers 5.x —
# modeling_chatglm.py:863 reads config.max_length, an attribute removed in v5.
# The value is assigned to self.max_sequence_length and never used (dead code),
# so falling back to config.seq_length is behavior-neutral.
# Then: NF4 bench for amc83_en + aime22_24_en (protocol identical to suite 2).
# Run as root in WSL:  bash /home/ubuntu/fix_chatglm3_rerun.sh

PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
TASKS=/home/ubuntu/bench/tasks
OUT=/home/ubuntu/bench/results
TFSCRIPT=/home/ubuntu/bench_transformers_task.py
M=/home/ubuntu/models/chatglm3-6b/modeling_chatglm.py

cd /home/ubuntu
say(){ echo "[$(date +%H:%M:%S)] $*"; }

systemctl stop llama 2>/dev/null
systemctl stop vllm 2>/dev/null
sleep 8

# --- patch (backup first; idempotent) ---
if ! grep -q "getattr(config, .max_length., config.seq_length)" "$M"; then
  runuser -u ubuntu -- cp "$M" "$M.bak_20260929"
  runuser -u ubuntu -- python3 - <<'EOF'
p = "/home/ubuntu/models/chatglm3-6b/modeling_chatglm.py"
s = open(p, encoding="utf-8").read()
old = "self.max_sequence_length = config.max_length"
new = "self.max_sequence_length = getattr(config, \"max_length\", config.seq_length)"
assert s.count(old) == 1, "expected exactly one occurrence"
open(p, "w", encoding="utf-8").write(s.replace(old, new))
print("PATCHED")
EOF
else
  say "patch already applied"
fi

# --- smoke: 2 items, short gen ---
say "SMOKE_START glm6b"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/chatglm3-6b nf4 \
  "$TASKS/amc83_en.jsonl" /tmp/smoke_glm6b.json --max-new 256 --n 2 --tag glm_smoke \
  || { say "SMOKE_FAIL glm6b — aborting, restoring services"; systemctl start vllm; exit 1; }
say "SMOKE_DONE glm6b"

# --- full runs ---
say "TF_START glm6b amc83_en"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/chatglm3-6b nf4 \
  "$TASKS/amc83_en.jsonl" "$OUT/r_glm6b_amc83_en.json" --max-new 4096 --tag glm6b \
  || say "TF_FAIL glm6b amc83_en"
say "TF_START glm6b aime22_24_en"
runuser -u ubuntu -- env HOME=/home/ubuntu "$PY" "$TFSCRIPT" /home/ubuntu/models/chatglm3-6b nf4 \
  "$TASKS/aime22_24_en.jsonl" "$OUT/r_glm6b_aime22_24_en.json" --max-new 4096 --tag glm6b \
  || say "TF_FAIL glm6b aime22_24_en"

# --- restore service state (vllm=opt-6.7b, llama stopped) ---
systemctl start vllm
say "GLM_RERUN_DONE"
