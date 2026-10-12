#!/bin/bash
# 2026-10-01 ~ 10-07：补全 results/data_stats/20260930_scores_merged_two_panels_colorblind.png 的缺失格子。
# 目标 = 左右 panel 模型并集 × 7 benchmarks，共 49 个缺失运行：
#   左（非思考/贪心, zh 任务, 2026-09-29 口径）缺 20：
#     q3_4b（vLLM 8K ctx）×5；k2nf4 / glm6b / q35_9b（transformers NF4）×5
#   右（思考+官方采样, 16K ctx, zh 任务）缺 29：
#     q354bt ×1（aime22_24）；14b / phi4r / pol4（vLLM）×6；sky7b / 3827（llama.cpp）×5
# 排序原则：可靠任务在前；2026-10-04 调整为 C2(27B) 先于 D(glm NF4)——27B 是关键列且 glm 已知耗时最长；任务内按列重要性
#   aime22_24 → amc83 → math250 → aime25 → cmath300 → gsm8k300。
# 可恢复：输出文件存在且 accuracy 非空、total_sec>30、n>0 视为完成（排除 glm6b 旧的 0 秒坏档）。
# 每任务 wall-cap：timeout -k 强杀，缺档留给监控轮次重试；引擎日志 /home/ubuntu/eng_fill_*.log。
# 部署：systemd fill-suite.service（Restart=on-failure, RuntimeMaxSec=6d）；日志 ~/bench/fill_suite.log。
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
cd /home/ubuntu
LOG=/home/ubuntu/bench/fill_suite.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

valid(){ # $1=out.json：有 accuracy、total_sec>30、n>0、错误率≤20% 才算完成（防 500 连环的垃圾档）
  [ -f "$1" ] || return 1
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    rs=d.get("results") or []
    errs=sum(1 for r in rs if r.get("err"))
    ok=(d.get("accuracy") is not None and d.get("total_sec",0)>30 and d.get("n",0)>0
        and errs <= d.get("n",1)*0.2)
    sys.exit(0 if ok else 1)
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

wait_ready(){ # port pattern
  local port=$1 pat=$2 i
  for i in $(seq 1 90); do
    curl -s --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null | grep -q "$pat" && return 0
    sleep 10
  done
  return 1
}

smoke(){ # port model
  local port=$1 m=$2 r
  r=$(curl -s --max-time 600 "http://localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Compute 17*23. Put the final answer in \\\\boxed{}.\"}],\"max_tokens\":512,\"temperature\":0}" | head -c 300)
  case "$r" in *'"content"'*) note "SMOKE_OK $m"; return 0;; *) note "SMOKE_FAIL $m :: $r"; return 1;; esac
}

start_vllm(){ # dir ctx extra-flags...（日志 eng_fill_<basename>.log）
  local dir=$1 ctx=$2; shift 2
  killall_engines
  nohup "$VLLM" serve "$dir" --gpu-memory-utilization 0.85 --max-model-len "$ctx" --enforce-eager \
    --port 8000 "$@" > "/home/ubuntu/eng_fill_$(basename "$dir").log" 2>&1 &
}

start_llama(){ # gguf alias extra-flags...
  local gguf=$1 alias=$2; shift 2
  killall_engines
  nohup "$LSRV" -m "$gguf" --port 8001 -ngl 999 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none \
    --alias "$alias" "$@" > "/home/ubuntu/eng_fill_$alias.log" 2>&1 &
}

run_api(){ # task out model conc mt cap_min think(0/1) [port]
  local t=$1 out=$2 m=$3 conc=$4 mt=$5 cap=$6 th=$7 port=${8:-8000}
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  note "RUN $t conc=$conc mt=$mt cap=${cap}m think=$th -> $(basename "$out")"
  local flags=()
  [ "$th" = 1 ] && flags=(--thinking --official-sampling)
  if timeout -k 120 $((cap*60)) "$PY" bench.py --port "$port" --model "$m" \
      --tasks "$T/$t.jsonl" --out "$out" --conc "$conc" --max-tokens "$mt" --timeout 3600 ${flags[@]+"${flags[@]}"}; then
    note "DONE $t acc=$("$PY" -c "import json;print(json.load(open('$out'))['accuracy'])" 2>/dev/null)"
  else
    note "FAIL_OR_CAP $t rc=$?（缺档，留给重试）"
  fi
}

run_tf(){ # model_dir task out max_new cap_min
  local md=$1 t=$2 out=$3 mn=$4 cap=$5
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  note "TF_RUN $t max_new=$mn cap=${cap}m -> $(basename "$out")"
  if timeout -k 120 $((cap*60)) runuser -u ubuntu -- env HOME=/home/ubuntu CUDA_HOME="$CUDA_HOME" \
      PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIBRARY_PATH="$LIBRARY_PATH" CPATH="$CPATH" \
      "$PY" /home/ubuntu/bench_transformers_task.py \
      "$md" nf4 "$T/$t.jsonl" "$out" --max-new "$mn" --tag "$(basename "$out" .json)"; then
    note "TF_DONE $t acc=$("$PY" -c "import json;print(json.load(open('$out'))['accuracy'])" 2>/dev/null)"
  else
    note "TF_FAIL_OR_CAP $t rc=$?（缺档，留给重试）"
    pkill -9 -f "bench_transformers_tas[k]" 2>/dev/null
  fi
}

think_model(){ # dir tag specs("task:mt:conc:cap" ...)
  local dir=$1 tag=$2; shift 2
  note "PHASE vllm-think $tag"
  start_vllm "$dir" 16384 --kv-cache-dtype fp8
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    for spec in "$@"; do
      IFS=: read -r t mt conc cap <<< "$spec"
      run_api "$t" "$R/r_${tag}_${t}_think.json" "$dir" "$conc" "$mt" "$cap" 1
    done
  else
    note "ENGINE_FAIL $tag（见 /home/ubuntu/eng_fill_$(basename "$dir").log）"
  fi
  killall_engines
  note "PHASE_DONE $tag"
}

# ===== 0) 环境准备：停用两个自启服务避免抢显存 =====
systemctl stop vllm llama 2>/dev/null
systemctl disable vllm llama 2>/dev/null
killall_engines
note "FILL_SUITE_START pid=$$ (49 cells: left20 + right29)"

# ===== A) vLLM 贪心：qwen3-4b ×5（8K ctx，run_bench_model.sh 口径）=====
note "PHASE A q3_4b greedy"
start_vllm /home/ubuntu/models/qwen3-4b 8192
if wait_ready 8000 qwen3-4b && smoke 8000 /home/ubuntu/models/qwen3-4b; then
  M=/home/ubuntu/models/qwen3-4b
  run_api cmath300  "$R/r_q3_4b_cmath.json"  "$M" 16 1024 60  0
  run_api gsm8k300  "$R/r_q3_4b_gsm.json"    "$M" 16 1536 90  0
  run_api math250   "$R/r_q3_4b_math.json"   "$M" 16 3072 120 0
  run_api aime24    "$R/r_q3_4b_aime24.json" "$M" 8  4096 90  0
  run_api aime25    "$R/r_q3_4b_aime25.json" "$M" 8  4096 90  0
else note "ENGINE_FAIL q3_4b"; fi
killall_engines

# ===== B) vLLM 思考（16K ctx + fp8 KV）=====
think_model /home/ubuntu/models/qwen3.5-4b              q354bt "aime22_24:14336:16:150"
think_model /home/ubuntu/models/qwen3-14b-awq           14b    "aime22_24:15000:8:300" "aime25:15000:8:120" "amc83:12288:16:240" "math250:12288:16:300" "cmath300:10240:16:240" "gsm8k300:10240:16:150"
think_model /home/ubuntu/models/phi-4-reasoning-plus-awq phi4r "aime22_24:14336:16:240" "aime25:14336:16:90" "amc83:12288:16:180" "math250:12288:16:360" "cmath300:10240:16:480" "gsm8k300:10240:16:480"

# ===== C1) llama.cpp 思考：sky7b（c16384 + parallel 4，与既有 sky7b 格子同口径）=====
note "PHASE C1 sky7b think"
start_llama /home/ubuntu/models/skywork-or1-math-7b-gguf/Skywork_Skywork-OR1-Math-7B-Q4_K_M.gguf sky7b -c 16384 --parallel 4
if wait_ready 8001 sky7b && smoke 8001 sky7b; then
  run_api aime22_24 "$R/r_sky7b_aime22_24_think.json" sky7b 4 12288 240 1 8001
  run_api amc83     "$R/r_sky7b_amc83_think.json"     sky7b 4 12288 150 1 8001
  run_api math250   "$R/r_sky7b_math250_think.json"   sky7b 4 12288 300 1 8001
  run_api cmath300  "$R/r_sky7b_cmath300_think.json"  sky7b 4 10240 240 1 8001
  run_api gsm8k300  "$R/r_sky7b_gsm8k300_think.json"  sky7b 4 10240 180 1 8001
else note "ENGINE_FAIL sky7b"; fi
killall_engines

# ===== C2) llama.cpp 思考：3827 27B（--parallel 1 单 slot：4 slot 时 KV 6.4G+权重 11G 超 16G 显存，
#          引擎会连环报 "Context size has been exceeded" 500；1 slot 与 r_3827_aime24_think 成功口径一致）=====
note "PHASE C2 3827 think"
start_llama /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf qwen3.8-27b -c 16384 --parallel 1
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_api aime22_24 "$R/r_3827_aime22_24_think.json" qwen3.8-27b 2 14000 990 1 8001
  run_api amc83     "$R/r_3827_amc83_think.json"     qwen3.8-27b 2 12288 990 1 8001
  run_api math250   "$R/r_3827_math250_think.json"   qwen3.8-27b 2 12288 990 1 8001
  run_api cmath300  "$R/r_3827_cmath300_think.json"  qwen3.8-27b 2 10240 600 1 8001
  run_api gsm8k300  "$R/r_3827_gsm8k300_think.json"  qwen3.8-27b 2 10240 990 1 8001
else note "ENGINE_FAIL 3827"; fi
killall_engines

# ===== D) transformers NF4 贪心（独占 GPU；glm6b 的 0 秒坏档会被 valid() 拒绝而重跑）=====
note "PHASE D NF4 greedy"
killall_engines
for m in k2-horizon-7b:k2nf4 chatglm3-6b:glm6b qwen3.5-9b:q35_9b; do
  dir=${m%%:*}; tag=${m##*:}
  run_tf "/home/ubuntu/models/$dir" cmath300 "$R/r_${tag}_cmath.json"  1024 $([ "$tag" = q35_9b ] && echo 300 || { [ "$tag" = k2nf4 ] && echo 240 || echo 150; })
  run_tf "/home/ubuntu/models/$dir" gsm8k300 "$R/r_${tag}_gsm.json"    1536 $([ "$tag" = q35_9b ] && echo 360 || { [ "$tag" = k2nf4 ] && echo 300 || echo 180; })
  run_tf "/home/ubuntu/models/$dir" math250  "$R/r_${tag}_math.json"   3072 $([ "$tag" = q35_9b ] && echo 420 || { [ "$tag" = k2nf4 ] && echo 360 || echo 990; })
  run_tf "/home/ubuntu/models/$dir" aime24   "$R/r_${tag}_aime24.json" 4096 $([ "$tag" = q35_9b ] && echo 210 || { [ "$tag" = k2nf4 ] && echo 150 || echo 990; })
  run_tf "/home/ubuntu/models/$dir" aime25   "$R/r_${tag}_aime25.json" 4096 $([ "$tag" = q35_9b ] && echo 210 || { [ "$tag" = k2nf4 ] && echo 150 || echo 990; })
done

# ===== B4) vLLM 思考：pol4（最慢之一，放后段；列重要性排序）=====
think_model /home/ubuntu/models/polaris-4b-preview pol4 "aime22_24:14336:16:420" "aime25:14336:16:180" "amc83:12288:16:300" "math250:12288:16:600" "cmath300:10240:16:600" "gsm8k300:10240:16:480"

# ===== E) 汇总 =====
note "SUMMARY"
"$PY" - <<'PYEOF'
import json, os
R = "/home/ubuntu/bench/results"
GREEDY = {t: [f"r_{tag}_{t}.json" for tag in ()] for t in ()}
cells = []
for tag in ("q3_4b", "k2nf4", "glm6b", "q35_9b"):
    for t in ("cmath", "gsm", "math", "aime24", "aime25"):
        cells.append((tag, t, f"r_{tag}_{t}.json"))
cells.append(("q354bt", "aime22_24", "r_q354bt_aime22_24_think.json"))
for tag in ("14b", "phi4r", "pol4"):
    for t in ("aime22_24", "aime25", "amc83", "math250", "cmath300", "gsm8k300"):
        cells.append((tag, t, f"r_{tag}_{t}_think.json"))
for tag in ("sky7b", "3827"):
    for t in ("aime22_24", "amc83", "math250", "cmath300", "gsm8k300"):
        cells.append((tag, t, f"r_{tag}_{t}_think.json"))
ok, miss = [], []
for tag, t, fn in cells:
    p = os.path.join(R, fn)
    try:
        d = json.load(open(p))
        good = d.get("accuracy") is not None and d.get("total_sec", 0) > 30 and d.get("n", 0) > 0
    except Exception:
        good = False
    (ok if good else miss).append((tag, t))
print(f"OK {len(ok)}/{len(cells)}")
for tag, t in miss:
    print(f"MISSING {tag} {t}")
PYEOF
note "FILL_SUITE_DONE"
touch /home/ubuntu/bench/FILL_SUITE_DONE
