#!/usr/bin/env python3
"""13 模型 × 7 benchmark × 2 方法（贪心/思考）全矩阵有效性检查（182 格）。"""
import json, os, sys
R = "/home/ubuntu/bench/results"
MODELS = ["354b", "q3_4b", "8b", "14b", "3827", "q35_9b", "k2nf4", "glm6b",
          "q34bt", "r18b", "sky7b", "pol4", "phi4r"]
T_TAG = {"354b": "q354bt"}  # Qwen3.5-4B 思考文件的历史 tag（r_q354bt_*_think.json）
# 贪心任务（9-29 口径：AMC83/AIME22-24 用 _en）；思考任务（zh 全套）
G_TASKS = ["cmath300", "gsm8k300", "math250", "amc83_en", "aime22_24_en", "aime24", "aime25"]
T_TASKS = ["cmath300", "gsm8k300", "math250", "amc83", "aime22_24", "aime24", "aime25"]
# 贪心文件名映射（短名）：cmath300->cmath 等；_en 保持
G_NAME = {"cmath300": "cmath", "gsm8k300": "gsm", "math250": "math",
          "amc83_en": "amc83_en", "aime22_24_en": "aime22_24_en", "aime24": "aime24", "aime25": "aime25"}

def valid(path):
    try:
        d = json.load(open(path))
        rs = d.get("results") or []
        errs = sum(1 for r in rs if r.get("err"))
        return (d.get("accuracy") is not None and d.get("total_sec", 0) > 30
                and d.get("n", 0) > 0 and errs <= d.get("n", 1) * 0.2)
    except Exception:
        return False

total = ok = 0
missing = []
for m in MODELS:
    for t in G_TASKS:
        total += 1
        p = os.path.join(R, f"r_{m}_{G_NAME[t]}.json")
        if valid(p):
            ok += 1
        else:
            missing.append(f"{m}/贪心/{t}")
    for t in T_TASKS:
        total += 1
        p = os.path.join(R, f"r_{T_TAG.get(m, m)}_{t}_think.json")
        if valid(p):
            ok += 1
        else:
            missing.append(f"{m}/思考/{t}")
print(f"OK {ok}/{total}")
for x in missing:
    print("MISSING", x)
sys.exit(0 if not missing else 1)
