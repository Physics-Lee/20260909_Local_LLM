#!/bin/bash
# 20261023-26 night2 queue (64h): factuality/knowledge benchmarks for the fleet + 2 new models.
# Benchmarks: SimpleQA-EN 1500 (stratified), Chinese-SimpleQA 1200, MMLU-Pro 1000.
# New models: openai/gpt-oss-20b (vLLM MXFP4) + Ornith-1.5-9B Q5_K_M (llama.cpp).
# Deadline 2026-10-26 04:30 CST. Resume-safe. Downloads run on Windows side (ModelDL20261023 task).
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
DLDIR=/mnt/c/20260909_Repositories/20260909_Local_LLM/tmp/models_dl
DEADLINE=$(date -d "2026-10-26 04:30" +%s)
cd /home/ubuntu
LOG=/home/ubuntu/bench/night2.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
NEED=2700
time_ok(){ [ "$(left)" -gt "$NEED" ]; }

valid_f(){
  [ -f "$1" ] || return 1
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    rs=d.get("results") or []
    sys.exit(0 if (d.get("accuracy_strict") is not None and d.get("n",0)>0
        and d.get("err_rate",1)<=0.2 and d.get("total_sec",0)>30) else 1)
except Exception:
    sys.exit(1)
PYEOF
}

killall_engines(){
  pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null; pkill -f "bench_fact[s]" 2>/dev/null
  sleep 5
  pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null; pkill -9 -f "bench_fact[s]" 2>/dev/null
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
start_vllm(){ nohup "$VLLM" serve "$1" --gpu-memory-utilization ${2:-0.85} --max-model-len ${3:-16384} \
    --enforce-eager --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng2_$4.log" 2>&1 & }
start_llama(){ nohup "$LSRV" -m "$1" --port 8001 -ngl 999 -c ${2:-8192} -ctk q8_0 -ctv q8_0 \
    --jinja --reasoning-format none --alias "$3" --parallel ${4:-4} > "/home/ubuntu/eng2_$3.log" 2>&1 & }
run_facts(){ # task out model grade zh conc mt cap temp port
  local t=$1 out=$2 m=$3 g=$4 zh=$5 conc=$6 mt=$7 cap=$8 temp=$9 port=${10:-8000}
  if valid_f "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME $t left=$(left)s need=${NEED}s"; return 1; }
  note "RUNF $t -> $(basename "$out") grade=$g zh=$zh conc=$conc mt=$mt temp=${temp:-greedy}"
  local flags=(--grade "$g" --conc "$conc" --max-tokens "$mt" --timeout 900)
  [ "$zh" = 1 ] && flags+=(--zh)
  if [ -n "${temp:-}" ]; then flags+=(--temp "$temp" --top-p 0.95); fi
  if timeout -k 120 $((cap*60)) "$PY" /home/ubuntu/bench/bench_facts.py --port "$port" --model "$m" \
      --tasks "$T/$t.jsonl" --out "$out" "${flags[@]}"; then
    note "DONEF $t strict=$("$PY" -c "import json;d=json.load(open('$out'));print(round(d['accuracy_strict'],4),round(d['accuracy_loose'],4))" 2>/dev/null)"
  else
    note "FAIL_OR_CAP $t rc=$?"
  fi
}
facts3(){ # dir tag temp  (three benchmarks for one vLLM-served model)
  local dir=$1 tag=$2 temp=${3:-}
  NEED=3000
  start_vllm "$dir" 0.85 16384 "$tag"
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    run_facts sqa_en1500 "$R/r_${tag}_sqaen.json" "$dir" exact 0 16 640 45 "$temp"
    run_facts csqa1200  "$R/r_${tag}_csqa.json"  "$dir" exact 1 16 640 40 "$temp"
    run_facts mmlupro1000 "$R/r_${tag}_mmlu.json" "$dir" letter 0 16 2048 60 "$temp"
  else note "ENGINE_FAIL $tag"; fi
  killall_engines
  note "PHASE_DONE $tag"
}

# ===== 0) take over GPU =====
systemctl disable --now vllm.service llama.service 2>/dev/null
killall_engines
note "NIGHT2_START left=$(left)s"

# ===== A) fleet vLLM models (downloads run in parallel on Windows side) =====
facts3 /home/ubuntu/models/qwen3.5-4b              q354b
facts3 /home/ubuntu/models/qwen3-4b                q3_4b
facts3 /home/ubuntu/models/qwen3-8b-awq            8b
facts3 /home/ubuntu/models/qwen3-14b-awq           14b
facts3 /home/ubuntu/models/polaris-4b-preview      pol4
facts3 /home/ubuntu/models/qwen3-4b-thinking-2507  q34bt 0.6
facts3 /home/ubuntu/models/r1-0528-qwen3-8b-awq    r18b 0.6

# ===== B) wait for downloads, import models, gpt-oss-20b =====
note "WAIT_DOWNLOADS"
for i in $(seq 1 240); do
  [ -f "$DLDIR/DL_DONE" ] && break
  sleep 60
done
if [ -f "$DLDIR/DL_DONE" ]; then
  note "downloads complete, importing"
  mkdir -p /home/ubuntu/models/gpt-oss-20b /home/ubuntu/models/ornith-1.5-9b
  cp -n "$DLDIR"/gptoss/* /home/ubuntu/models/gpt-oss-20b/ 2>/dev/null
  cp -n "$DLDIR"/ornith/* /home/ubuntu/models/ornith-1.5-9b/ 2>/dev/null
  ls -la /home/ubuntu/models/gpt-oss-20b/ | tail -4
  NEED=5400
  G=/home/ubuntu/models/gpt-oss-20b
  note "PHASE gptoss attempt1"
  start_vllm "$G" 0.90 8192 gptoss_a1
  if ! wait_ready 8000 "$G" || ! smoke 8000 "$G"; then
    killall_engines; note "gptoss attempt2 (tighter)"
    start_vllm "$G" 0.93 4096 gptoss_a2
    if ! wait_ready 8000 "$G" || ! smoke 8000 "$G"; then
      killall_engines; note "ENGINE_FAIL gptoss (16GB not enough - documented)"
    else
      run_facts sqa_en1500 "$R/r_gptoss_sqaen.json" "$G" exact 0 16 1280 60 ""
      run_facts csqa1200  "$R/r_gptoss_csqa.json"  "$G" exact 1 16 1280 50 ""
      run_facts mmlupro1000 "$R/r_gptoss_mmlu.json" "$G" letter 0 16 3072 80 ""
    fi
  else
    run_facts sqa_en1500 "$R/r_gptoss_sqaen.json" "$G" exact 0 16 1280 60 ""
    run_facts csqa1200  "$R/r_gptoss_csqa.json"  "$G" exact 1 16 1280 50 ""
    run_facts mmlupro1000 "$R/r_gptoss_mmlu.json" "$G" letter 0 16 3072 80 ""
  fi
  killall_engines
  note "PHASE_DONE gptoss"
else
  note "DOWNLOADS_MISSING after wait - skip new models"
fi

# ===== C) llama.cpp: Ornith-9B then 27B =====
NEED=5400
O=/home/ubuntu/models/ornith-1.5-9b/Ornith-1.5-9B-Q5_K_M.gguf
if [ -f "$O" ]; then
  note "PHASE orn9b"
  start_llama "$O" 8192 orn9b 4
  if wait_ready 8001 orn9b && smoke 8001 orn9b; then
    run_facts sqa_en1500 "$R/r_orn9b_sqaen.json" orn9b exact 0 4 640 60 ""
    run_facts csqa1200  "$R/r_orn9b_csqa.json"  orn9b exact 1 4 640 50 ""
    run_facts mmlupro1000 "$R/r_orn9b_mmlu.json" orn9b letter 0 4 2048 90 ""
  else note "ENGINE_FAIL orn9b (arch may need newer llama.cpp - see eng2_orn9b.log)"; fi
  killall_engines
  note "PHASE_DONE orn9b"
fi
NEED=7200
G27=/home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf
start_llama "$G27" 8192 qwen3.8-27b 4
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_facts sqa_en1500 "$R/r_3827_sqaen.json" qwen3.8-27b exact 0 4 640 90 ""
  run_facts csqa1200  "$R/r_3827_csqa.json"  qwen3.8-27b exact 1 4 640 70 ""
  run_facts mmlupro1000 "$R/r_3827_mmlu.json" qwen3.8-27b letter 0 4 2048 150 ""
else note "ENGINE_FAIL 3827"; fi
killall_engines
note "PHASE_DONE 3827_facts"

# ===== E) flagships full sets =====
NEED=7200
facts_full(){ local dir=$1 tag=$2 temp=${3:-}
  start_vllm "$dir" 0.85 16384 "${tag}_full"
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    run_facts sqa_en "$R/r_${tag}_sqaen_full.json" "$dir" exact 0 16 640 90 "$temp"
    run_facts csqa   "$R/r_${tag}_csqa_full.json"  "$dir" exact 1 16 640 70 "$temp"
  else note "ENGINE_FAIL ${tag}_full"; fi
  killall_engines
  note "PHASE_DONE ${tag}_full"
}
facts_full /home/ubuntu/models/qwen3.5-4b q354b
if [ -d /home/ubuntu/models/gpt-oss-20b ] && [ -f "$R/r_gptoss_sqaen.json" ]; then
  facts_full /home/ubuntu/models/gpt-oss-20b gptoss ""
fi

# ===== F) wrap up =====
killall_engines
systemctl enable vllm.service 2>/dev/null
touch /home/ubuntu/bench/NIGHT2_DONE
note "NIGHT2_DONE left=$(left)s"
# appended post-launch safety: self-stop (pure append)
systemctl stop night2
