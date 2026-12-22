#!/bin/bash
# 20261026 night2c: MMLU-Pro CLOZE (fill-in) variant for recognition-vs-recall
# hallucination profiling. Waits for NIGHT2B_DONE marker, then runs each model
# once on mmlu_cloze1000. Deadline today 19:00.
set -u
export HOME=/home/ubuntu
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export VLLM_USE_V2_MODEL_RUNNER=0
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
VLLM=/home/ubuntu/miniconda3/envs/vllm/bin/vllm
LSRV=/home/ubuntu/llama.cpp/build/bin/llama-server
R=/home/ubuntu/bench/results
T=/home/ubuntu/bench/tasks
DEADLINE=$(date -d "2026-10-26 19:00" +%s)
cd /home/ubuntu
LOG=/home/ubuntu/bench/night2c.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
NEED=1500
time_ok(){ [ "$(left)" -gt "$NEED" ]; }
valid_f(){
  [ -f "$1" ] || return 1
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    sys.exit(0 if (d.get("accuracy_strict") is not None and d.get("n",0)>0
        and d.get("err_rate",1)<=0.2 and d.get("total_sec",0)>30) else 1)
except Exception:
    sys.exit(1)
PYEOF
}
killall_engines(){
  pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null; pkill -f "bench_fact[s]" 2>/dev/null
  sleep 5; pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null; pkill -9 -f "bench_fact[s]" 2>/dev/null
  sleep 3
}
wait_ready(){ local port=$1 pat=$2 i
  for i in $(seq 1 90); do
    curl -s --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null | grep -q "$pat" && return 0
    sleep 10
  done
  return 1
}
smoke(){ local port=$1 m=$2 r
  r=$(curl -s --max-time 300 "http://localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with just the number.\"}],\"max_tokens\":256,\"temperature\":0}" | head -c 300)
  case "$r" in *'"content"'*) return 0;; *) note "SMOKE_FAIL $m"; return 1;; esac
}
run_cloze(){ # out model conc cap temp port  (engine must be up)
  local out=$1 m=$2 conc=$3 cap=$4 temp=$5 port=${6:-8000}
  if valid_f "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME left=$(left)s"; return 1; }
  note "RUNC mmlu_cloze1000 -> $(basename "$out")"
  local flags=(--grade exact --conc "$conc" --max-tokens 640 --timeout 900)
  [ -n "${temp:-}" ] && flags+=(--temp "$temp" --top-p 0.95)
  if timeout -k 120 $((cap*60)) "$PY" /home/ubuntu/bench/bench_facts.py --port "$port" --model "$m" \
      --tasks "$T/mmlu_cloze1000.jsonl" --out "$out" "${flags[@]}"; then
    note "DONEC strict=$("$PY" -c "import json;d=json.load(open('$out'));print(round(d['accuracy_strict'],4),round(d['accuracy_loose'],4))" 2>/dev/null)"
  else
    note "FAIL_OR_CAP rc=$?"
  fi
}
# 0) wait for night2b to finish
note "NIGHT2C_START waiting for NIGHT2B_DONE left=$(left)s"
for i in $(seq 1 720); do
  [ -f /home/ubuntu/bench/NIGHT2B_DONE ] && break
  sleep 60
done
[ -f /home/ubuntu/bench/NIGHT2B_DONE ] || { note "ABORT night2b never finished"; exit 1; }
# also wait out its final engine cleanup
sleep 120
systemctl disable --now vllm.service llama.service 2>/dev/null
killall_engines
note "night2b done, cloze phase begins"
for spec in \
  "qwen3.5-4b:q354b:" "qwen3-4b:q3_4b:" "qwen3-8b-awq:8b:" "qwen3-14b-awq:14b:" \
  "polaris-4b-preview:pol4:" "qwen3-4b-thinking-2507:q34bt:0.6" "r1-0528-qwen3-8b-awq:r18b:0.6"; do
  IFS=: read -r dir tag temp <<< "$spec"
  NEED=1200
  D=/home/ubuntu/models/$dir
  nohup "$VLLM" serve "$D" --gpu-memory-utilization 0.85 --max-model-len 16384 \
    --enforce-eager --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng2c_$tag.log" 2>&1 &
  if wait_ready 8000 "$D" && smoke 8000 "$D"; then
    run_cloze "$R/r_${tag}_mmlucloze.json" "$D" 16 25 "$temp"
  else note "ENGINE_FAIL $tag"; fi
  killall_engines
  note "PHASE_DONE $tag"
done
NEED=4500
start_llama(){ nohup "$LSRV" -m /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf --port 8001 -ngl 999 -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias qwen3.8-27b --parallel 4 > /home/ubuntu/eng2c_3827.log 2>&1 & }
start_llama
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_cloze "$R/r_3827_mmlucloze.json" qwen3.8-27b 4 60 "" 8001
else note "ENGINE_FAIL 3827"; fi
killall_engines
systemctl enable vllm.service 2>/dev/null
touch /home/ubuntu/bench/NIGHT2C_DONE
note "NIGHT2C_DONE left=$(left)s"
systemctl stop night2c
