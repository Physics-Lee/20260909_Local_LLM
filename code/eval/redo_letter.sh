#!/bin/bash
# redo_letter.sh v3 - rerun mmlupro1000 for r18b/q34bt with bench_facts2.py
# (robust letter extraction). Idempotent via mtime vs backup, retry x2, restore-on-fail.
R=/home/ubuntu/bench/results
T=/home/ubuntu/bench/tasks
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python3.12
VLLM=/home/ubuntu/miniconda3/envs/vllm/bin/vllm
LOG=/home/ubuntu/bench/redo_letter.log
note(){ echo "=== [$(date '+%F %T')] $*" >> "$LOG"; }
killall_engines(){
  pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null; pkill -f "bench_fact[s]" 2>/dev/null
  sleep 5; pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null; pkill -9 -f "bench_fact[s]" 2>/dev/null
  sleep 3
}
wait_ready(){ local port=$1 pat=$2 i
  for i in $(seq 1 60); do
    curl -s --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null | grep -q "$pat" && return 0
    sleep 10
  done
  return 1
}
note "REDO_START v3 - night2b assumed done, verifying"
st=$(systemctl is-active night2b 2>/dev/null)
if [ "$st" != "inactive" ] && [ "$st" != "failed" ]; then
  note "night2b still $st - aborting"; exit 1
fi
killall_engines
for spec in "r1-0528-qwen3-8b-awq:r18b" "qwen3-4b-thinking-2507:q34bt"; do
  IFS=: read -r dir tag <<< "$spec"
  J="$R/r_${tag}_mmlu.json"; B="$R/r_${tag}_mmlu_v1bad.bak"
  # recover from an interrupted earlier run: restore original if it was moved away
  if [ ! -f "$J" ] && [ -f "$B" ]; then
    mv "$B" "$J"; note "restored original $tag before redo"
  fi
  # idempotent: skip only if a redo output NEWER than its backup exists (mtime marker)
  if [ -f "$B" ] && [ "$J" -nt "$B" ]; then
    note "SKIP redo $tag (already redone)"; continue
  fi
  [ -f "$J" ] && mv "$J" "$B" && note "backup r_${tag}_mmlu"
  ok=0
  for attempt in 1 2; do
    killall_engines
    nohup "$VLLM" serve "/home/ubuntu/models/$dir" --gpu-memory-utilization 0.85 --max-model-len 16384 \
      --enforce-eager --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng2e_${tag}_a${attempt}.log" 2>&1 &
    if wait_ready 8000 "/home/ubuntu/models/$dir"; then
      note "RUNC $tag mmlupro1000 attempt=$attempt (bench_facts2)"
      "$PY" /home/ubuntu/bench/bench_facts2.py --port 8000 --model "/home/ubuntu/models/$dir" \
        --tasks "$T/mmlupro1000.jsonl" --out "$J" \
        --grade letter --conc 16 --max-tokens 2048 --timeout 900 --temp 0.6 --top-p 0.95 >> "$LOG" 2>&1
      if "$PY" -c "import json;d=json.load(open('$J'));assert d['results'] and d['err_rate']<=0.2" 2>/dev/null; then
        note "DONEC $tag attempt=$attempt strict=$($PY -c "import json;d=json.load(open('$J'));print(round(d['accuracy_strict'],4))" 2>/dev/null)"
        ok=1; break
      else
        note "BADOUT $tag attempt=$attempt - retry"; rm -f "$J"
      fi
    else
      note "ENGINE_FAIL $tag attempt=$attempt (redo)"
    fi
  done
  if [ $ok -eq 0 ] && [ -f "$B" ]; then
    mv "$B" "$J"; note "RESTORE $tag original (artifact) file - redo failed twice"
  fi
done
killall_engines
note "REDO_DONE"
