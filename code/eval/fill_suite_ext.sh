#!/bin/bash
# 2026-10-08 扩展套件：13 模型 × 7 benchmark × 2 种测试方法（贪心 + 思考/官方采样）补全 70 格。
# 前置：等待 fill_suite.sh 的 FILL_SUITE_DONE 标记（等待期零 GPU 占用，避免与主套件抢卡）。
# 缺口构成（182 格中已有 106，主套件在跑 6，本脚本负责余下 70）：
#   T  思考补列 ×14：q3_4b（vLLM）、qwen3-8b-awq（vLLM）各 7
#   G  贪心补列 ×35：q34bt/r18b/phi4r/pol4（vLLM 8K）+ sky7b（llama.cpp）各 7
#   N  NF4 思考 ×21：k2nf4/q35_9b/glm6b（transformers --sampling，glm 无思考能力仅采样）
# 协议：贪心=temp0（预算 1024/1536/3072/4096，AMC83/AIME22-24 用 _en 任务，与 9-29 口径一致）；
#       思考=官方采样（16K ctx，aime 14336 / math+amc 12288 / 其余 10240；NF4 路线预算减半档）。
# 注意：思考模型贪心列会因重复循环+小预算严重截断而接近 0 分——这是该对比的已知结论（README 坑6）。
# 部署：systemd fill-suite-ext.service；日志 ~/bench/fill_ext.log；完成标记 ~/bench/FILL_EXT_DONE。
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
LOG=/home/ubuntu/bench/fill_ext.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

# ===== 0) 等主套件收官（最长 7 天）=====
note "EXT_START pid=$$ 等待 FILL_SUITE_DONE..."
for i in $(seq 1 10080); do
  [ -f /home/ubuntu/bench/FILL_SUITE_DONE ] && break
  sleep 60
done
[ -f /home/ubuntu/bench/FILL_SUITE_DONE ] || { note "EXT_ABORT 主套件标记未出现"; exit 1; }
note "主套件已收官，EXT 接力开始"
systemctl stop fill-suite 2>/dev/null   # 防监控轮次误重启主套件与本套件抢卡

valid(){ # accuracy 非空 + total_sec>30 + n>0 + 错误率≤20%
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
  case "$r" in *'"content"'*) note "SMOKE_OK $m"; return 0;; *) note "SMOKE_FAIL $m :: $r"; return 1;; esac
}

start_vllm(){ local dir=$1 ctx=$2; shift 2
  killall_engines
  nohup "$VLLM" serve "$dir" --gpu-memory-utilization 0.85 --max-model-len "$ctx" --enforce-eager \
    --port 8000 "$@" > "/home/ubuntu/eng_ext_$(basename "$dir").log" 2>&1 &
}

run_api(){ # task out model conc mt cap think(0/1) [port]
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

run_tf(){ # model_dir task out max_new cap_min extra-flags...
  local md=$1 t=$2 out=$3 mn=$4 cap=$5; shift 5
  if valid "$out"; then note "SKIP existing $(basename "$out")"; return 0; fi
  note "TF_RUN $t max_new=$mn cap=${cap}m $* -> $(basename "$out")"
  if timeout -k 120 $((cap*60)) runuser -u ubuntu -- env HOME=/home/ubuntu CUDA_HOME="$CUDA_HOME" \
      PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIBRARY_PATH="$LIBRARY_PATH" CPATH="$CPATH" \
      "$PY" /home/ubuntu/bench_transformers_task.py \
      "$md" nf4 "$T/$t.jsonl" "$out" --max-new "$mn" --tag "$(basename "$out" .json)" "$@"; then
    note "TF_DONE $t acc=$("$PY" -c "import json;print(json.load(open('$out'))['accuracy'])" 2>/dev/null)"
  else
    note "TF_FAIL_OR_CAP $t rc=$?（缺档，留给重试）"
    pkill -9 -f "bench_transformers_tas[k]" 2>/dev/null
  fi
}

# ===== T) vLLM 思考补列（16K ctx + fp8 KV）=====
think_model(){ local dir=$1 tag=$2; shift 2
  note "PHASE ext-vllm-think $tag"
  start_vllm "$dir" 16384 --kv-cache-dtype fp8
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    for spec in "$@"; do
      IFS=: read -r t mt conc cap <<< "$spec"
      run_api "$t" "$R/r_${tag}_${t}_think.json" "$dir" "$conc" "$mt" "$cap" 1
    done
  else
    note "ENGINE_FAIL $tag"
  fi
  killall_engines
  note "PHASE_DONE $tag"
}
think_model /home/ubuntu/models/qwen3-4b     q3_4b "aime24:14336:16:240" "aime25:14336:16:240" "aime22_24:14336:16:300" "math250:12288:16:420" "amc83:12288:16:240" "cmath300:10240:16:300" "gsm8k300:10240:16:240"
think_model /home/ubuntu/models/qwen3-8b-awq 8b    "aime24:14336:16:240" "aime25:14336:16:240" "aime22_24:14336:16:300" "math250:12288:16:420" "amc83:12288:16:240" "cmath300:10240:16:300" "gsm8k300:10240:16:240"

# ===== G) 贪心补列（思考模型的贪心列；vLLM 8K ctx；AMC83/AIME22-24 用 _en 任务）=====
greedy_model(){ local dir=$1 tag=$2; shift 2
  note "PHASE ext-vllm-greedy $tag"
  start_vllm "$dir" 8192
  if wait_ready 8000 "$dir" && smoke 8000 "$dir"; then
    for spec in "$@"; do
      IFS=: read -r t mt conc cap <<< "$spec"
      run_api "$t" "$R/r_${tag}_${t}.json" "$dir" "$conc" "$mt" "$cap" 0
    done
  else
    note "ENGINE_FAIL $tag"
  fi
  killall_engines
  note "PHASE_DONE $tag"
}
greedy_model /home/ubuntu/models/qwen3-4b-thinking-2507      q34bt "cmath300:1024:16:120" "gsm8k300:1536:16:180" "math250:3072:16:300" "aime24:4096:8:180" "aime25:4096:8:180" "amc83_en:4096:16:180" "aime22_24_en:4096:8:300"
greedy_model /home/ubuntu/models/r1-0528-qwen3-8b-awq        r18b  "cmath300:1024:16:120" "gsm8k300:1536:16:180" "math250:3072:16:300" "aime24:4096:8:180" "aime25:4096:8:180" "amc83_en:4096:16:180" "aime22_24_en:4096:8:300"
greedy_model /home/ubuntu/models/polaris-4b-preview          pol4  "cmath300:1024:16:120" "gsm8k300:1536:16:180" "math250:3072:16:300" "aime24:4096:8:180" "aime25:4096:8:180" "amc83_en:4096:16:180" "aime22_24_en:4096:8:300"
greedy_model /home/ubuntu/models/phi-4-reasoning-plus-awq    phi4r "cmath300:1024:16:180" "gsm8k300:1536:16:240" "math250:3072:16:420" "aime24:4096:8:240" "aime25:4096:8:240" "amc83_en:4096:16:240" "aime22_24_en:4096:8:420"

# sky7b 贪心（llama.cpp；贪心预算 ≤4096，-c 8192 4 slot）
note "PHASE ext-llama-greedy sky7b"
killall_engines
nohup "$LSRV" -m /home/ubuntu/models/skywork-or1-math-7b-gguf/Skywork_Skywork-OR1-Math-7B-Q4_K_M.gguf \
  --port 8001 -ngl 999 -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias sky7b --parallel 4 \
  > /home/ubuntu/eng_ext_sky7b.log 2>&1 &
if wait_ready 8001 sky7b && smoke 8001 sky7b; then
  run_api cmath300      "$R/r_sky7b_cmath.json"      sky7b 4 1024 120 0 8001
  run_api gsm8k300      "$R/r_sky7b_gsm.json"        sky7b 4 1536 180 0 8001
  run_api math250       "$R/r_sky7b_math.json"       sky7b 4 3072 300 0 8001
  run_api aime24        "$R/r_sky7b_aime24.json"     sky7b 4 4096 180 0 8001
  run_api aime25        "$R/r_sky7b_aime25.json"     sky7b 4 4096 180 0 8001
  run_api amc83_en      "$R/r_sky7b_amc83_en.json"   sky7b 4 4096 180 0 8001
  run_api aime22_24_en  "$R/r_sky7b_aime22_24_en.json" sky7b 4 4096 300 0 8001
else note "ENGINE_FAIL sky7b-greedy"; fi
killall_engines

# 3827 贪心重跑 AIME24/25：9 月旧档错误率 80%/73%（reasoning-format 修复前遗留），valid() 会拒绝并重测
note "PHASE ext-llama-greedy 3827 aime rerun"
nohup "$LSRV" -m /home/ubuntu/models/qwen3.8-27b-gguf/Qwen3.8-27B-UD-IQ3_XXS.gguf \
  --port 8001 -ngl 999 -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-format none --alias qwen3.8-27b --parallel 4 \
  > /home/ubuntu/eng_ext_3827g.log 2>&1 &
if wait_ready 8001 qwen3.8-27b && smoke 8001 qwen3.8-27b; then
  run_api aime24 "$R/r_3827_aime24.json" qwen3.8-27b 4 4096 240 0 8001
  run_api aime25 "$R/r_3827_aime25.json" qwen3.8-27b 4 4096 240 0 8001
else note "ENGINE_FAIL 3827-greedy-rerun"; fi
killall_engines

# ===== N) NF4 思考（transformers --sampling；k2/9b 加 --thinking，glm 仅采样）=====
note "PHASE ext-nf4-think"
for spec in \
  "k2-horizon-7b:k2nf4:1:cmath300:6144:420"  "k2-horizon-7b:k2nf4:1:gsm8k300:6144:480"  "k2-horizon-7b:k2nf4:1:math250:8192:720" \
  "k2-horizon-7b:k2nf4:1:amc83:8192:420"     "k2-horizon-7b:k2nf4:1:aime22_24:10240:480" "k2-horizon-7b:k2nf4:1:aime24:10240:180" "k2-horizon-7b:k2nf4:1:aime25:10240:180" \
  "qwen3.5-9b:q35_9b:1:cmath300:6144:480"    "qwen3.5-9b:q35_9b:1:gsm8k300:6144:600"    "qwen3.5-9b:q35_9b:1:math250:8192:990" \
  "qwen3.5-9b:q35_9b:1:amc83:8192:540"       "qwen3.5-9b:q35_9b:1:aime22_24:10240:600"  "qwen3.5-9b:q35_9b:1:aime24:10240:240"  "qwen3.5-9b:q35_9b:1:aime25:10240:240" \
  "chatglm3-6b:glm6b:0:cmath300:6144:300"    "chatglm3-6b:glm6b:0:gsm8k300:6144:360"    "chatglm3-6b:glm6b:0:math250:8192:990" \
  "chatglm3-6b:glm6b:0:amc83:8192:540"       "chatglm3-6b:glm6b:0:aime22_24:10240:600"  "chatglm3-6b:glm6b:0:aime24:10240:240"  "chatglm3-6b:glm6b:0:aime25:10240:240"
do
  IFS=: read -r dir tag think t mn cap <<< "$spec"
  flags=""
  [ "$think" = 1 ] && flags="--thinking"
  run_tf "/home/ubuntu/models/$dir" "$t" "$R/r_${tag}_${t}_think.json" "$mn" "$cap" --sampling $flags
done

# ===== 汇总 =====
note "EXT_SUMMARY"
"$PY" /home/ubuntu/check_cells.py 2>/dev/null || true
note "FILL_EXT_DONE"
touch /home/ubuntu/bench/FILL_EXT_DONE
