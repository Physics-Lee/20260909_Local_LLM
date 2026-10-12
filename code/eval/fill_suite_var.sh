#!/bin/bash
# 2026-10-10：思考模式 AIME24/25 第二采样（方差分析用）。等 FILL_SUITE_EXT 的 FILL_EXT_DONE 标记后
# 自动接力（会 stop ext 防抢卡）。产出 r_<tag>_aime2X_think_s2.json；README 收尾时汇总 avg@2 与波动。
# 便宜优先、27B 殿后；预算硬截止 2026-10-12 06:00（用户 09:00 回来前留 3h 缓冲）。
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
DEADLINE=$(date -d "2026-10-12 06:00" +%s)
cd /home/ubuntu
LOG=/home/ubuntu/bench/fill_var.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
time_ok(){ [ "$(left)" -gt 2700 ]; }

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
  pkill -f "bench_transformers_tas[k]" 2>/dev/null; pkill -f "bench.p[y]" 2>/dev/null
  sleep 5
  pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null
  pkill -9 -f "bench_transformers_tas[k]" 2>/dev/null; pkill -9 -f "bench.p[y]" 2>/dev/null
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
run_api(){ # task out model conc mt cap think port
  local t=$1 out=$2 m=$3 conc=$4 mt=$5 cap=$6 port=${7:-8000}
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  time_ok || { note "SKIP_TIME $t left=$(left)s"; return 1; }
  note "RUN $t -> $(basename "$out")"
  if timeout -k 120 $((cap*60)) "$PY" bench.py --port "$port" --model "$m" \
      --tasks "$T/$t.jsonl" --out "$out" --conc "$conc" --max-tokens "$mt" --timeout 3600 --thinking --official-sampling; then
    note "DONE $t"
  else
    note "FAIL_OR_CAP $t rc=$?"
  fi
}
think2(){ local dir=$1 tag=$2; shift 2
  time_ok || { note "SKIP_MODEL_TIME $tag"; return; }
  note "VAR vllm $tag"
  killall_engines
  nohup "$VLLM" serve "$dir" --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager \
    --kv-cache-dtype fp8 --port 8000 > "/home/ubuntu/eng_var_$tag.log" 2>&1 &
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    for t in aime24 aime25; do
      local mt=14336 conc=16
      [ "$tag" = 14b ] && mt=15000 && conc=8
      run_api "$t" "$R/r_${tag}_${t}_think_s2.json" "$dir" "$conc" "$mt" 240
    done
  else note "ENGINE_FAIL $tag"; fi
  killall_engines
}

# ===== 0) 等 ext 收官 =====
note "VAR_START 等待 FILL_EXT_DONE..."
for i in $(seq 1 1440); do
  [ -f /home/ubuntu/bench/FILL_EXT_DONE ] && break
  sleep 60
done
[ -f /home/ubuntu/bench/FILL_EXT_DONE ] || { note "VAR_ABORT ext 标记未出现"; exit 1; }
note "ext 已收官，VAR 接力（stop ext 防抢卡）"
systemctl stop fill-suite-ext 2>/dev/null
killall_engines

# ===== 1) vLLM 模型（便宜优先）=====
think2 /home/ubuntu/models/qwen3-4b               q3_4b
think2 /home/ubuntu/models/qwen3-8b-awq           8b
think2 /home/ubuntu/models/qwen3-4b-thinking-2507 q34bt
think2 /home/ubuntu/models/r1-0528-qwen3-8b-awq   r18b
think2 /home/ubuntu/models/qwen3-14b-awq          14b
think2 /home/ubuntu/models/phi-4-reasoning-plus-awq phi4r
think2 /home/ubuntu/models/polaris-4b-preview     pol4

# ===== 2) sky7b（llama.cpp 4-slot）=====
if time_ok; then
  note "VAR llama sky7b"
  killall_engines
  nohup "$LSRV" -m /home/ubuntu/models/skywork-or1-math-7b-gguf/Skywork_Skywork-OR1-Math-7B-Q4_K_M.gguf \
    --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias sky7b --parallel 4 \
    > /home/ubuntu/eng_var_sky7b.log 2>&1 &
  if wait_ready 8001 sky7b && smoke 8001 sky7b; then
    run_api aime24 "$R/r_sky7b_aime24_think_s2.json" sky7b 4 12288 120 8001
    run_api aime25 "$R/r_sky7b_aime25_think_s2.json" sky7b 4 12288 120 8001
  else note "ENGINE_FAIL sky7b"; fi
  killall_engines
fi

# ===== 3) NF4 三连（glm 有 cache 垫片）=====
nf4_2(){ local dir=$1 tag=$2; shift 2
  time_ok || { note "SKIP_MODEL_TIME $tag"; return; }
  for t in aime24 aime25; do
    local out="$R/r_${tag}_${t}_think_s2.json"
    valid "$out" && { note "SKIP $(basename "$out")"; continue; }
    time_ok || { note "SKIP_TIME $t"; break; }
    note "VAR_TF $tag $t"
    timeout -k 120 24000 runuser -u ubuntu -- env HOME=/home/ubuntu CUDA_HOME="$CUDA_HOME" \
      PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIBRARY_PATH="$LIBRARY_PATH" CPATH="$CPATH" \
      "$PY" /home/ubuntu/bench_transformers_task.py "$dir" nf4 "$T/${t}.jsonl" "$out" \
      --max-new 10240 --sampling --thinking --tag "${tag}_${t}_s2" || note "TF_FAIL $tag $t"
    sleep 10
  done
}
nf4_2 /home/ubuntu/models/chatglm3-6b glm6b
nf4_2 /home/ubuntu/models/k2-horizon-7b k2nf4
nf4_2 /home/ubuntu/models/qwen3.5-9b q35_9b

# ===== 4) 27B 殿后（时间不够自动跳过）=====
if time_ok; then
  note "VAR llama 3827"
  killall_engines
  nohup "$LSRV" -m /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf \
    --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias qwen3.8-27b --parallel 1 \
    > /home/ubuntu/eng_var_3827.log 2>&1 &
  if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
    run_api aime24 "$R/r_3827_aime24_think_s2.json" qwen3.8-27b 2 14000 420 8001
    run_api aime25 "$R/r_3827_aime25_think_s2.json" qwen3.8-27b 2 14000 420 8001
  else note "ENGINE_FAIL 3827"; fi
  killall_engines
fi

note "VAR_SUMMARY left=$(left)s"
"$PY" - <<'PYEOF'
import json, glob, os
rows = {}
for f in glob.glob('/home/ubuntu/bench/results/r_*_aime2*_think_s2.json'):
    tag = os.path.basename(f).split('_')[1]
    d = json.load(open(f))
    rows.setdefault(tag, {})[f.split('_')[-3]] = round(d['accuracy']*100, 1)
print("s2 samples:", rows)
PYEOF
note "FILL_VAR_DONE"
touch /home/ubuntu/bench/FILL_VAR_DONE
systemctl stop fill-var 2>/dev/null
