#!/bin/bash
# 20261026 night2b: completion rerun after grader bug (n(g) -> n(gold)) + machine sleep.
# Redoes sqaen/csqa for 5 vLLM models, mmlu for 14b/pol4, all-3 for q34bt/r18b, 3827 last.
# Bad err=1.0 files are rejected by valid_f and overwritten. Deadline today 16:30.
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
DEADLINE=$(date -d "2026-10-26 16:30" +%s)
cd /home/ubuntu
LOG=/home/ubuntu/bench/night2b.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
NEED=1800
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
start_vllm(){ nohup "$VLLM" serve "$1" --gpu-memory-utilization 0.85 --max-model-len 16384 \
    --enforce-eager --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng2b_$2.log" 2>&1 & }
start_llama(){ nohup "$LSRV" -m "$1" --port 8001 -ngl 999 -c 8192 -ctk q8_0 -ctv q8_0 \
    --jinja --reasoning-format none --alias "$2" --parallel 4 > "/home/ubuntu/eng2b_$2.log" 2>&1 & }
run_facts(){ # task out model grade zh conc mt cap temp port
  local t=$1 out=$2 m=$3 g=$4 zh=$5 conc=$6 mt=$7 cap=$8 temp=$9 port=${10:-8000}
  if valid_f "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME $t left=$(left)s need=${NEED}s"; return 1; }
  note "RUNF $t -> $(basename "$out")"
  local flags=(--grade "$g" --conc "$conc" --max-tokens "$mt" --timeout 900)
  [ "$zh" = 1 ] && flags+=(--zh)
  [ -n "${temp:-}" ] && flags+=(--temp "$temp" --top-p 0.95)
  if timeout -k 120 $((cap*60)) "$PY" /home/ubuntu/bench/bench_facts.py --port "$port" --model "$m" \
      --tasks "$T/$t.jsonl" --out "$out" "${flags[@]}"; then
    note "DONEF $t strict=$("$PY" -c "import json;d=json.load(open('$out'));print(round(d['accuracy_strict'],4),round(d['accuracy_loose'],4))" 2>/dev/null)"
  else
    note "FAIL_OR_CAP $t rc=$?"
  fi
}
# ===== 0) =====
systemctl disable --now vllm.service llama.service 2>/dev/null
killall_engines
note "NIGHT2B_START left=$(left)s"
# ===== 1) vLLM fleet: fix sqaen/csqa + missing mmlu =====
for spec in \
  "qwen3.5-4b:q354b:" "qwen3-4b:q3_4b:" "qwen3-8b-awq:8b:" "qwen3-14b-awq:14b:" \
  "polaris-4b-preview:pol4:" "qwen3-4b-thinking-2507:q34bt:0.6" "r1-0528-qwen3-8b-awq:r18b:0.6"; do
  IFS=: read -r dir tag temp <<< "$spec"
  NEED=1800
  start_vllm /home/ubuntu/models/$dir "$tag"
  if wait_ready 8000 /home/ubuntu/models/$dir && smoke 8000 /home/ubuntu/models/$dir; then
    run_facts sqa_en1500 "$R/r_${tag}_sqaen.json" /home/ubuntu/models/$dir exact 0 16 640 20 "$temp"
    run_facts csqa1200  "$R/r_${tag}_csqa.json"  /home/ubuntu/models/$dir exact 1 16 640 18 "$temp"
    run_facts mmlupro1000 "$R/r_${tag}_mmlu.json" /home/ubuntu/models/$dir letter 0 16 2048 45 "$temp"
  else note "ENGINE_FAIL $tag"; fi
  killall_engines
  note "PHASE_DONE $tag"
done
# ===== 2) 27B llama.cpp =====
NEED=5400
start_llama /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf qwen3.8-27b
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_facts sqa_en1500 "$R/r_3827_sqaen.json" qwen3.8-27b exact 0 4 640 60 ""
  run_facts csqa1200  "$R/r_3827_csqa.json"  qwen3.8-27b exact 1 4 640 45 ""
  run_facts mmlupro1000 "$R/r_3827_mmlu.json" qwen3.8-27b letter 0 4 2048 120 ""
else note "ENGINE_FAIL 3827"; fi
killall_engines
note "PHASE_DONE 3827_facts"
# ===== wrap =====
systemctl enable vllm.service 2>/dev/null
touch /home/ubuntu/bench/NIGHT2B_DONE
note "NIGHT2B_DONE left=$(left)s"
systemctl stop night2b
