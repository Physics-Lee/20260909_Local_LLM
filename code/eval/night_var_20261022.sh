#!/bin/bash
# 2026-10-22 night queue: AIME think-mode variance study (avg@4 completion) + DeepScaleR fix probe.
# Deadline 2026-10-23 08:45 CST (user back ~09:30). Resume-safe: valid() skips existing/bad files.
# Run as systemd service night-var (survives WSL idle kill). ASCII only (console encoding).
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
DEADLINE=$(date -d "2026-10-23 08:45" +%s)
cd /home/ubuntu
LOG=/home/ubuntu/bench/night_var.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
NEED=2700
time_ok(){ [ "$(left)" -gt "$NEED" ]; }

valid(){
  [ -f "$1" ] || return 1
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    rs=d.get("results") or []
    errs=sum(1 for r in rs if r.get("err"))
    sys.exit(0 if (d.get("accuracy") is not None and d.get("total_sec",0)>30 and d.get("n",0)>0
        and errs<=d.get("n",1)*0.2) else 1)
except Exception:
    sys.exit(1)
PYEOF
}

killall_engines(){
  pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null
  pkill -f "bench_transformers_tas[k]" 2>/dev/null; pkill -f "bench.p[y]" 2>/dev/null; pkill -f "dsr_prob[e]" 2>/dev/null
  sleep 5
  pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null
  pkill -9 -f "bench_transformers_tas[k]" 2>/dev/null; pkill -9 -f "bench.p[y]" 2>/dev/null; pkill -9 -f "dsr_prob[e]" 2>/dev/null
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
  r=$(curl -s --max-time 600 "http://localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Compute 17*23. Put the final answer in \\\\boxed{}.\"}],\"max_tokens\":512,\"temperature\":0}" | head -c 300)
  case "$r" in *'"content"'*) return 0;; *) note "SMOKE_FAIL $m"; return 1;; esac
}
start_vllm(){ # dir logname
  nohup "$VLLM" serve "$1" --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager \
    --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng_night_$2.log" 2>&1 &
}
start_llama(){ # gguf alias
  LD_LIBRARY_PATH="$LD_LIBRARY_PATH" nohup "$LSRV" -m "$1" --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 \
    --jinja --reasoning-format none --alias "$2" --parallel 1 > "/home/ubuntu/eng_night_$2.log" 2>&1 &
}
run_api(){ # task out model conc mt cap think port
  local t=$1 out=$2 m=$3 conc=$4 mt=$5 cap=$6 th=$7 port=${8:-8000}
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME $t left=$(left)s need=${NEED}s"; return 1; }
  note "RUN $t -> $(basename "$out") conc=$conc mt=$mt think=$th"
  local flags=()
  [ "$th" = 1 ] && flags=(--thinking --official-sampling)
  if timeout -k 120 $((cap*60)) "$PY" bench.py --port "$port" --model "$m" \
      --tasks "$T/$t.jsonl" --out "$out" --conc "$conc" --max-tokens "$mt" --timeout 3600 ${flags[@]+"${flags[@]}"}; then
    note "DONE $t acc=$("$PY" -c "import json;print(json.load(open('$out'))['accuracy'])" 2>/dev/null)"
  else
    note "FAIL_OR_CAP $t rc=$? (missing file -> retry next check)"
  fi
}
run_tf(){ # model_dir task out max_new cap_min extra-flags...
  local md=$1 t=$2 out=$3 mn=$4 cap=$5; shift 5
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME $t left=$(left)s need=${NEED}s"; return 1; }
  note "TF_RUN $t max_new=$mn cap=${cap}m $* -> $(basename "$out")"
  if timeout -k 120 $((cap*60)) runuser -u ubuntu -- env HOME=/home/ubuntu CUDA_HOME="$CUDA_HOME" \
      PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIBRARY_PATH="$LIBRARY_PATH" CPATH="$CPATH" \
      "$PY" /home/ubuntu/bench_transformers_task.py \
      "$md" nf4 "$T/$t.jsonl" "$out" --max-new "$mn" --tag "$(basename "$out" .json)" "$@"; then
    note "TF_DONE $t acc=$("$PY" -c "import json;print(json.load(open('$out'))['accuracy'])" 2>/dev/null)"
  else
    note "TF_FAIL_OR_CAP $t rc=$? (missing file -> retry next check)"
    pkill -9 -f "bench_transformers_tas[k]" 2>/dev/null
  fi
}
acc_of(){ "$PY" -c "import json;print(json.load(open('$1'))['accuracy'])" 2>/dev/null; }

# ===== 0) take over GPU =====
systemctl stop vllm llama 2>/dev/null
killall_engines
note "NIGHT_VAR_START left=$(left)s"

# ===== 1) qwen3-4b: s3+s4 both benches (top-2 contender, cheap) =====
NEED=2400
D=/home/ubuntu/models/qwen3-4b
start_vllm "$D" q3_4b
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime24 "$R/r_q3_4b_aime24_think_s3.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_q3_4b_aime25_think_s3.json" "$D" 16 14336 60 1
  run_api aime24 "$R/r_q3_4b_aime24_think_s4.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_q3_4b_aime25_think_s4.json" "$D" 16 14336 60 1
else note "ENGINE_FAIL q3_4b"; fi
killall_engines
note "PHASE_DONE q3_4b"

# ===== 2) qwen3-8b-awq: s3+s4 =====
NEED=2100
D=/home/ubuntu/models/qwen3-8b-awq
start_vllm "$D" 8b
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime24 "$R/r_8b_aime24_think_s3.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_8b_aime25_think_s3.json" "$D" 16 14336 60 1
  run_api aime24 "$R/r_8b_aime24_think_s4.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_8b_aime25_think_s4.json" "$D" 16 14336 60 1
else note "ENGINE_FAIL 8b"; fi
killall_engines
note "PHASE_DONE 8b"

# ===== 3) thinking-2507: aime24 s3+s4, aime25 s2+s3+s4 =====
NEED=2100
D=/home/ubuntu/models/qwen3-4b-thinking-2507
start_vllm "$D" q34bt
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime25 "$R/r_q34bt_aime25_think_s2.json" "$D" 16 14336 60 1
  run_api aime24 "$R/r_q34bt_aime24_think_s3.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_q34bt_aime25_think_s3.json" "$D" 16 14336 60 1
  run_api aime24 "$R/r_q34bt_aime24_think_s4.json" "$D" 16 14336 60 1
  run_api aime25 "$R/r_q34bt_aime25_think_s4.json" "$D" 16 14336 60 1
else note "ENGINE_FAIL q34bt"; fi
killall_engines
note "PHASE_DONE q34bt"

# ===== 4) DeepScaleR-1.5B fix probe (0/30 mystery): 3 configs on aime24 =====
NEED=2400
D=/home/ubuntu/models/deepscaler-1.5b
start_vllm "$D" dsr15
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  # cfg A: chat, model-card sampling (temp 0.6 top_p 0.95), no thinking kwarg effect on this template
  if valid "$R/r_dsr15_aime24_t06.json"; then note "SKIP dsr t06"; else
    note "RUN dsr cfgA chat t0.6"
    timeout -k 120 5400 "$PY" bench.py --port 8000 --model "$D" --tasks "$T/aime24.jsonl" \
      --out "$R/r_dsr15_aime24_t06.json" --conc 16 --max-tokens 15000 --timeout 3600 --temp 0.6 --top-p 0.95 \
      && note "DONE dsr t06 acc=$(acc_of "$R/r_dsr15_aime24_t06.json")" || note "FAIL dsr t06"
  fi
  # cfg B: completions, template + explicit "<think>\n" prefill, temp 0.6 top_p 0.95
  if valid "$R/r_dsr15_aime24_prefill.json"; then note "SKIP dsr prefill"; else
    note "RUN dsr cfgB prefill completions"
    timeout -k 120 5400 "$PY" /home/ubuntu/bench/dsr_probe.py \
      && note "DONE dsr prefill acc=$(acc_of "$R/r_dsr15_aime24_prefill.json")" || note "FAIL dsr prefill"
  fi
  # cfg C: chat greedy (repetition-loop check, pitfall 6)
  if valid "$R/r_dsr15_aime24_greedy2.json"; then note "SKIP dsr greedy2"; else
    note "RUN dsr cfgC greedy"
    timeout -k 120 5400 "$PY" bench.py --port 8000 --model "$D" --tasks "$T/aime24.jsonl" \
      --out "$R/r_dsr15_aime24_greedy2.json" --conc 16 --max-tokens 15000 --timeout 3600 \
      && note "DONE dsr greedy2 acc=$(acc_of "$R/r_dsr15_aime24_greedy2.json")" || note "FAIL dsr greedy2"
  fi
else note "ENGINE_FAIL dsr15"; fi
killall_engines
note "PHASE_DONE dsr15"

# ===== 5) qwen3-14b-awq: s2+s3+s4 (mt 15000 conc 8 per fill_var) =====
NEED=3300
D=/home/ubuntu/models/qwen3-14b-awq
start_vllm "$D" 14b
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime24 "$R/r_14b_aime24_think_s2.json" "$D" 8 15000 75 1
  run_api aime25 "$R/r_14b_aime25_think_s2.json" "$D" 8 15000 75 1
  run_api aime24 "$R/r_14b_aime24_think_s3.json" "$D" 8 15000 75 1
  run_api aime25 "$R/r_14b_aime25_think_s3.json" "$D" 8 15000 75 1
  run_api aime24 "$R/r_14b_aime24_think_s4.json" "$D" 8 15000 75 1
  run_api aime25 "$R/r_14b_aime25_think_s4.json" "$D" 8 15000 75 1
else note "ENGINE_FAIL 14b"; fi
killall_engines
note "PHASE_DONE 14b"

# ===== 6) K2-Horizon NF4: aime24 s2 (top of AIME24 leaderboard, n=1 so far) =====
NEED=9900
run_tf /home/ubuntu/models/k2-horizon-7b aime24 "$R/r_k2nf4_aime24_think_s2.json" 10240 200 --sampling --thinking
note "PHASE_DONE k2nf4_aime24_s2"

# ===== 7) polaris-4b: s2+s3+s4 =====
NEED=5100
D=/home/ubuntu/models/polaris-4b-preview
start_vllm "$D" pol4
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime24 "$R/r_pol4_aime24_think_s2.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_pol4_aime25_think_s2.json" "$D" 16 14336 75 1
  run_api aime24 "$R/r_pol4_aime24_think_s3.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_pol4_aime25_think_s3.json" "$D" 16 14336 75 1
  run_api aime24 "$R/r_pol4_aime24_think_s4.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_pol4_aime25_think_s4.json" "$D" 16 14336 75 1
else note "ENGINE_FAIL pol4"; fi
killall_engines
note "PHASE_DONE pol4"

# ===== 8) r1-0528-8b: s2+s3+s4 =====
NEED=2400
D=/home/ubuntu/models/r1-0528-qwen3-8b-awq
start_vllm "$D" r18b
if wait_ready 8000 "$D" && smoke 8000 "$D"; then
  run_api aime24 "$R/r_r18b_aime24_think_s2.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_r18b_aime25_think_s2.json" "$D" 16 14336 75 1
  run_api aime24 "$R/r_r18b_aime24_think_s3.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_r18b_aime25_think_s3.json" "$D" 16 14336 75 1
  run_api aime24 "$R/r_r18b_aime24_think_s4.json" "$D" 16 14336 75 1
  run_api aime25 "$R/r_r18b_aime25_think_s4.json" "$D" 16 14336 75 1
else note "ENGINE_FAIL r18b"; fi
killall_engines
note "PHASE_DONE r18b"

# ===== 9) 27B llama.cpp: aime24 s2 (single slot) =====
NEED=9000
G=/home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf
start_llama "$G" qwen3.8-27b
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_api aime24 "$R/r_3827_aime24_think_s2.json" qwen3.8-27b 2 14000 240 1 8001
else note "ENGINE_FAIL 3827"; fi
killall_engines
note "PHASE_DONE 3827_aime24_s2"

# ===== 10) K2 NF4: aime25 s2 =====
NEED=9900
run_tf /home/ubuntu/models/k2-horizon-7b aime25 "$R/r_k2nf4_aime25_think_s2.json" 10240 200 --sampling --thinking
note "PHASE_DONE k2nf4_aime25_s2"

# ===== 11) 27B llama.cpp: aime25 s2 =====
NEED=9900
start_llama "$G" qwen3.8-27b
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_api aime25 "$R/r_3827_aime25_think_s2.json" qwen3.8-27b 2 14000 240 1 8001
else note "ENGINE_FAIL 3827 aime25"; fi
killall_engines
note "PHASE_DONE 3827_aime25_s2"

# ===== wrap up: restore vllm.service to a known-good config, leave stopped =====
killall_engines
sed -i "s|ExecStart=.*vllm serve.*|ExecStart=/home/ubuntu/miniconda3/envs/vllm/bin/vllm serve /home/ubuntu/models/qwen3.5-4b --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8|" /etc/systemd/system/vllm.service
systemctl daemon-reload
touch /home/ubuntu/bench/NIGHT_VAR_DONE
note "NIGHT_VAR_DONE left=$(left)s"

# appended post-launch (safe: pure append to running script): self-stop so
# Restart=always on night-var.service does not loop the finished queue forever.
# NOTE 2026-10-22 17:45: vllm/llama units were set Restart=no + stopped mid-night
# (crash-loop collision); morning wrap-up must restore Restart=always in both units.
systemctl unmask vllm.service llama.service 2>/dev/null || true
systemctl stop night-var
