#!/bin/bash
# 2026-10-09：glm6b 贪心 AIME24/25 分块收尾（主套件最后 2 格）。
# 背景：无 cache 逐步重算在长题上显存随 item 累积，约第 8-12 题时 vGPU 崩溃连坐 WSL VM（10-09 两次实锤）。
# 方案：每 8 题一个独立进程（显存归零重置），跑完合并落盘，最后写 FILL_SUITE_DONE 交棒扩展套件。
# 部署：systemd fill-glm.service；日志 ~/bench/fill_glm.log。
set -u
export HOME=/home/ubuntu
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
PY=/home/ubuntu/miniconda3/envs/vllm/bin/python
R=/home/ubuntu/bench/results
T=/home/ubuntu/bench/tasks
cd /home/ubuntu
LOG=/home/ubuntu/bench/fill_glm.log
exec >>"$LOG" 2>&1
note(){ echo "=== [$(date '+%F %T')] $* ==="; }

valid(){
  [ -f "$1" ] || return 1
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    rs=d.get("results") or []
    errs=sum(1 for r in rs if r.get("err"))
    sys.exit(0 if (d.get("accuracy") is not None and d.get("total_sec",0)>30
        and d.get("n",0)>=30 and errs<=d.get("n",1)*0.2) else 1)
except Exception:
    sys.exit(1)
PYEOF
}

note "GLM_CHUNKED_START"
for task in aime24 aime25; do
  out="$R/r_glm6b_${task}.json"
  if valid "$out"; then note "SKIP $task (已完整)"; continue; fi
  rm -f "$R"/chunks_glm_${task}_*.json
  ok=1
  for off in 0 8 16 24; do
    ck="$R/chunks_glm_${task}_${off}.json"
    note "CHUNK $task off=$off n=8"
    if ! timeout -k 120 30000 runuser -u ubuntu -- env HOME=/home/ubuntu CUDA_HOME="$CUDA_HOME" \
        PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIBRARY_PATH="$LIBRARY_PATH" CPATH="$CPATH" \
        "$PY" /home/ubuntu/bench_transformers_task.py \
        /home/ubuntu/models/chatglm3-6b nf4 "$T/${task}.jsonl" "$ck" \
        --max-new 4096 --offset "$off" --n 8 --tag "glm_${task}_${off}"; then
      note "CHUNK_FAIL $task off=$off（重试由服务重启兜底）"; ok=0; break
    fi
    sleep 10   # 进程退出释放显存后再起下一段
  done
  [ "$ok" = 1 ] || continue
  "$PY" - "$task" <<'PYEOF'
import json, sys, time
task = sys.argv[1]
chunks = []
for off in (0, 8, 16, 24):
    chunks += json.load(open(f"/home/ubuntu/bench/results/chunks_glm_{task}_{off}.json"))["results"]
n = len(chunks)
ok = sum(1 for r in chunks if r["ok"])
out = {"accuracy": ok / n, "n": n,
       "total_sec": sum(r.get("sec", 0) for r in chunks),
       "results": chunks}
p = f"/home/ubuntu/bench/results/r_glm6b_{task}.json"
json.dump(out, open(p, "w"), ensure_ascii=False, indent=1)
print(f"MERGED {task}: {ok}/{n} = {ok/n*100:.1f}%")
PYEOF
  note "DONE $task acc=$("$PY" -c "import json;print(round(json.load(open('$out'))['accuracy']*100,1))" 2>/dev/null)"
done

if valid "$R/r_glm6b_aime24.json" && valid "$R/r_glm6b_aime25.json"; then
  note "GLM_CHUNKED_ALL_DONE → 交棒扩展套件"
  touch /home/ubuntu/bench/FILL_SUITE_DONE
  systemctl stop fill-glm 2>/dev/null
else
  note "GLM_CHUNKED_INCOMPLETE（服务重启重试缺段）"
  exit 1
fi
