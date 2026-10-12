#!/bin/bash
# 2026-09-29 夜间数学套件（思考模式 + 官方采样）：8 新模型
#   Phase1 vLLM×5（cmath/gsm8k/math/amc/aime22_24/aime24/aime25 全套）
#   Phase2 llama.cpp×3（aime24→aime25→amc83→aime22_24，超时自适应）
# 特性：看门狗压制 systemd 自启引擎（无 sudo 环境）；已存在输出跳过；每模型时间上限。
# 运行：WSL 内 bash run_math_suite_think.sh ；日志 tail -f ~/bench/suite_math_think.log
set -u
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export VLLM_USE_V2_MODEL_RUNNER=0
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
VLLM=/home/ubuntu/miniconda3/envs/vllm/bin/vllm
LSRV=/home/ubuntu/llama.cpp/build/bin/llama-server
PIDF=/home/ubuntu/my_engine.pid
cd /home/ubuntu
LOG=/home/ubuntu/bench/suite_math_think.log
exec >>"$LOG" 2>&1
DEADLINE=$(( $(date +%s) + 3*3600 ))   # 白天补跑：q354bt（Qwen3.5-4B 思考全套），3h 预算
note(){ echo "=== [$(date '+%F %T')] $* ==="; }
left(){ echo $(( DEADLINE - $(date +%s) )); }

killall_engines(){
  pkill -f "vllm [s]erve" 2>/dev/null; pkill -f "llama-[s]erver" 2>/dev/null
  sleep 5
  pkill -9 -f "vllm [s]erve" 2>/dev/null; pkill -9 -f "llama-[s]erver" 2>/dev/null
  sleep 3; rm -f $PIDF
}
# 看门狗：杀掉 cmdline 不含 $CURDIR 的 vllm/llama 引擎（压制 systemd 自启的 k2）
start_watchdog(){
  ( while :; do
      for p in $(pgrep -f "vllm [s]erve"; pgrep -f "llama-[s]erver"); do
        cl=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
        case "$cl" in *"$CURDIR"*) ;; *) kill -9 "$p" 2>/dev/null ;; esac
      done
      sleep 4
    done ) &
  WDPID=$!
}
stop_watchdog(){ [ -n "${WDPID:-}" ] && kill "$WDPID" 2>/dev/null; WDPID=""; }

wait_ready(){ # <port> <模式串>
  local port=$1 pat=$2 i
  for i in $(seq 1 100); do
    curl -s --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null | grep -q "$pat" && return 0
    sleep 10
  done
  return 1
}
smoke(){ # <port> <model>
  local port=$1 m=$2 r
  r=$(curl -s --max-time 900 "http://localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"计算 17*23，一步步推理，最终答案放在 \\\\boxed{} 中。\"}],\"max_tokens\":2048,\"temperature\":1.0,\"top_p\":0.95,\"chat_template_kwargs\":{\"enable_thinking\":true}}" | head -c 200)
  echo "$r" | head -c 120; echo
  case "$r" in *'"content"'*) case "$r" in *"$m"*) return 0;; *) echo "SMOKE_WRONG_MODEL"; return 1;; esac;; *) return 1;; esac
}
run_task(){ # <port> <model> <task名> <conc> <maxtok> <est_min>
  local port=$1 m=$2 t=$3 conc=$4 mt=$5 est=$6
  local out="bench/results/r_${TAG}_${t}_think.json"
  if [ -f "$out" ]; then note "SKIP existing $(basename $out)"; return 0; fi
  if [ "$(left)" -lt $(( est*60 + 240 )) ]; then note "SKIP_TIME $t left=$(left)s est=${est}m"; return 1; fi
  note "RUN $t conc=$conc mt=$mt"
  $PY bench.py --port "$port" --model "$m" --tasks "bench/tasks/$t.jsonl" --out "$out" \
      --conc "$conc" --max-tokens "$mt" --timeout 3600 --thinking --official-sampling
  note "DONE $t"
}

# ---- 0) 等 AceReason 下载收尾（最长 20 分钟）----
for i in $(seq 1 40); do
  f=/home/ubuntu/models/acereason-nemotron-1.1-7b-gguf/AceReason-Nemotron-1.1-7B-Q4_K_M.gguf
  if [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null)" -gt 4000000000 ] && ! pgrep -f "hf [d]ownload" >/dev/null; then break; fi
  sleep 30
done
note "RUNNER START deadline_in=$(left)s"

# ---- Phase 1：vLLM ×5（AIME 优先——仅剩 pol4/dsr15 未跑，r18b/q34bt 靠 skip-existing 跳过）----
VT="aime24:35 aime25:35 math250:45 amc83:35 cmath300:30 gsm8k300:15 aime22_24:55"
VM="
q354bt:/home/ubuntu/models/qwen3.5-4b:200
"
# 白天补跑（2026-09-30）：仅 Qwen3.5-4B 思考全套，同口径补齐右图参考系列；其余模型已靠 r_*_think.json 落盘
while IFS=: read -r tag dir cap; do
  [ -z "$tag" ] && continue
  TAG=$tag; CURDIR=$dir
  note "PHASE1 $tag cap=${cap}m left=$(left)s"
  killall_engines; start_watchdog
  nohup $VLLM serve "$dir" --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8 --port 8000 > /home/ubuntu/eng_$tag.log 2>&1 &
  echo $! > $PIDF
  if wait_ready 8000 "$dir"; then
    note "$tag READY"; smoke 8000 "$dir" && note "$tag SMOKE_OK" || note "$tag SMOKE_WARN"
    m0=$(date +%s)
    for spec in $VT; do
      t=${spec%%:*}; est=${spec##*:}
      used=$(( ($(date +%s)-m0)/60 ))
      [ $(( used + est )) -gt "$cap" ] && { note "SKIP_CAP $tag $t used=${used}m cap=$cap"; continue; }
      case $t in aime24|aime25|aime22_24) mt=14336;; math250|amc83) mt=12288;; *) mt=10240;; esac
      run_task 8000 "$dir" "$t" 16 "$mt" "$est"
    done
  else
    note "$tag ENGINE_FAILED (见 eng_$tag.log)"
  fi
  stop_watchdog; killall_engines
  note "$tag PHASE_DONE left=$(left)s"
done <<< "$VM"

# ---- Phase 2：llama.cpp ×3，aime24→aime25→amc83→aime22_24 ----
GT="aime24:20 aime25:20 amc83:25 aime22_24:40"
GM=""   # 本次补跑不含 GGUF（omn14/acr7b 待另行安排）
while IFS=: read -r tag gguf; do
  [ -z "$tag" ] && continue
  TAG=$tag; CURDIR=$gguf
  if [ "$(left)" -lt 2700 ]; then note "SKIP_MODEL_TIME $tag left=$(left)s"; continue; fi
  note "PHASE2 $tag left=$(left)s"
  killall_engines; start_watchdog
  nohup $LSRV -m "$gguf" --port 8001 -ngl 999 -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias "$tag" --parallel 4 > /home/ubuntu/eng_$tag.log 2>&1 &
  echo $! > $PIDF
  if wait_ready 8001 "$tag"; then
    note "$tag READY"; smoke 8001 "$tag" && note "$tag SMOKE_OK" || note "$tag SMOKE_WARN"
    for spec in $GT; do
      t=${spec%%:*}; est=${spec##*:}
      run_task 8001 "$tag" "$t" 4 12288 "$est"
    done
  else
    note "$tag ENGINE_FAILED 降 ctx 重试"
    killall_engines; start_watchdog
    nohup $LSRV -m "$gguf" --port 8001 -ngl 999 -c 12288 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias "$tag" --parallel 4 > /home/ubuntu/eng_$tag.log 2>&1 &
    echo $! > $PIDF
    if wait_ready 8001 "$tag"; then
      note "$tag READY(12k)"
      for spec in $GT; do t=${spec%%:*}; est=${spec##*:}; run_task 8001 "$tag" "$t" 4 10240 "$est"; done
    else note "$tag ENGINE_FAILED_FINAL"; fi
  fi
  stop_watchdog; killall_engines
  note "$tag PHASE_DONE left=$(left)s"
done <<< "$GM"

# ---- 汇总 ----
note "SUMMARY"
$PY - <<'EOF'
import json, glob, os
TASKS = ['aime24','aime25','math250','cmath300','gsm8k300','amc83','aime22_24']
ORDER = ['r18b','q34bt','q354bt','phi4r','pol4','dsr15','omn14','sky7b','acr7b']
rows = {}
for f in glob.glob('/home/ubuntu/bench/results/r_*_think.json'):
    b = os.path.basename(f)
    tag = b.split('_')[1]; task = b.rsplit('_think.json',1)[0].split('_',2)[2]
    try: d = json.load(open(f))
    except Exception: continue
    rows.setdefault(tag, {})[task] = round(d.get('accuracy',0)*100,1)
print(f"{'model':8s} " + " ".join(f"{t:>8s}" for t in TASKS))
for tag in ORDER:
    if tag in rows:
        print(f"{tag:8s} " + " ".join(f"{rows[tag].get(t,'-'):>8}" for t in TASKS))
json.dump(rows, open('/home/ubuntu/bench/results/summary_math_think.json','w'), ensure_ascii=False, indent=1)
EOF
note "ALL_SUITE_DONE"
