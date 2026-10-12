#!/bin/bash
# K2-Horizon-7B-FP8 on AMC83 + AIME22-24 (English task files: amc83_en / aime22_24_en).
# Thinking protocol per official model card: reasoning_effort=high, temp=1.0, top_p=0.95.
# vLLM 0.28.0 has no k2_horizon reasoning parser -> served without one; bench grades via last \boxed.
# 16G VRAM: weights 10.3G + fp8 KV -> max-model-len 24576 (model card wants >=32k output, best we can do).
# Run as root inside WSL:  bash /mnt/c/20260909_Repositories/20260909_Local_LLM/code/eval/run_k2fp8_amc_aime.sh
# Results: /home/ubuntu/bench/results/r_k2fp8_amc83_en.json / r_k2fp8_aime22_24_en.json

LOG=/home/ubuntu/bench/results/suite_k2fp8.log
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
SV=/etc/systemd/system/vllm.service
MP=/home/ubuntu/models/k2-horizon-7b-fp8
TASKS=/home/ubuntu/bench/tasks
OUT=/home/ubuntu/bench/results

exec > >(tee -a "$LOG") 2>&1
cd /home/ubuntu

say(){ echo "[$(date +%H:%M:%S)] $*"; }

ORIG_VLLM_EXECS=$(grep "^ExecStart" "$SV" | head -1)

# fresh bench.py from repo (adds --reasoning-effort / --temp / --top-p)
tr -d '\r' < /mnt/c/20260909_Repositories/20260909_Local_LLM/code/eval/bench.py > /home/ubuntu/bench.py

say "===== SUITE START k2fp8 (amc83_en 83 + aime22_24_en 90, effort=high temp=1.0 top_p=0.95) ====="

systemctl stop vllm 2>/dev/null
sleep 5
sed -i "s|^ExecStart=.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve ${MP} --gpu-memory-utilization 0.85 --max-model-len 24576 --enforce-eager --kv-cache-dtype fp8 --trust-remote-code|" "$SV"
systemctl daemon-reload
systemctl start vllm
ok=1
for i in $(seq 1 90); do
  if curl -s --max-time 5 http://localhost:8000/v1/models 2>/dev/null | grep -q "k2-horizon-7b-fp8"; then
    say "VLLM_READY k2-horizon-7b-fp8"; ok=0; break
  fi
  sleep 8
done
if [ "$ok" -ne 0 ]; then
  say "VLLM_TIMEOUT"
  journalctl -u vllm -n 60 --no-pager
  sed -i "s|^ExecStart=.*|${ORIG_VLLM_EXECS}|" "$SV"
  systemctl daemon-reload
  systemctl start vllm
  say "===== SUITE ABORT (service restored) ====="
  exit 1
fi

# smoke test: verify raw output shape + throughput before the full run
say "SMOKE_START"
$PY - <<'EOF'
import requests, time
t0 = time.time()
r = requests.post("http://localhost:8000/v1/chat/completions", json={
  "model": "/home/ubuntu/models/k2-horizon-7b-fp8",
  "messages": [{"role": "user", "content": "What is 17*23? End your reply with \\boxed{answer}."}],
  "max_tokens": 2048, "temperature": 1.0, "top_p": 0.95,
  "chat_template_kwargs": {"reasoning_effort": "high"}}, timeout=600)
d = r.json()["choices"][0]
msg = d["message"]
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
cu = d.get("usage", {})
print("SMOKE finish:", d.get("finish_reason"), "| content_len:", len(content), "| reasoning_len:", len(reasoning))
print("SMOKE completion_tokens:", cu.get("completion_tokens"), "| wall_sec:", round(time.time()-t0, 1),
      "| tok/s:", round(cu.get("completion_tokens", 0) / max(time.time()-t0, 0.1), 1))
print("SMOKE tail:", content[-200:].replace("\n", " "))
EOF
say "SMOKE_DONE"

for T in amc83_en aime22_24_en; do
  say "BENCH_START $T"
  runuser -u ubuntu -- "$PY" bench.py --port 8000 --model "$MP" \
    --tasks "$TASKS/$T.jsonl" --out "$OUT/r_k2fp8_${T}.json" \
    --conc 6 --max-tokens 22000 --timeout 1900 \
    --reasoning-effort high --temp 1.0 --top-p 0.95 || say "BENCH_FAIL $T"
  say "BENCH_DONE $T"
done

# restore original service state
systemctl stop vllm 2>/dev/null
sleep 3
sed -i "s|^ExecStart=.*|${ORIG_VLLM_EXECS}|" "$SV"
systemctl daemon-reload
systemctl start vllm
say "===== SUITE DONE ====="
