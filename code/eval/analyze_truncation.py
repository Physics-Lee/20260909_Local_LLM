#!/usr/bin/env python3
"""2026-10-22 night M5: truncation & failure-mode analysis across ALL think-mode runs.

Scans every r_*_think*.json in the WSL bench results, aggregates per model:
err rate, gen_len percentiles, long-generation fraction (truncation proxy),
and correct-vs-wrong length split. gen_len is CHARACTER length of content;
~4 chars/token for English reasoning, so >=48k chars ~ >=12k tokens ~ near
the 14336-token budget cap. Proxy metrics, honestly labeled as such.
Outputs: 20261022_truncation.md + 20261022_truncation.png. ASCII console only.
"""
import glob, json, os, re
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK_RE = re.compile(r"^(.+?)_(aime22_24|aime22|aime23|aime24|aime25|aime26|amc83|math250|cmath300|gsm8k300|olymp250|omni250|svamp300)$")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")
OUT_MD = os.path.join(ROOT, "results", "data_stats", "20261022_truncation.md")
OUT_PNG = os.path.join(ROOT, "results", "data_stats", "20261022_truncation.png")

NAMES = {
    "q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ", "q34bt": "Thinking-2507",
    "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "r18b": "R1-0528-8B",
    "k2nf4": "K2-Horizon-7B", "3827": "Qwen3.8-27B", "q354bt": "Qwen3.5-4B",
    "dsr15": "DeepScaleR-1.5B", "sky7b": "Skywork-OR1-Math", "phi4r": "Phi-4R-plus",
    "glm6b": "ChatGLM3-6B", "q35_9b": "Qwen3.5-9B",
}
LONG = 48000  # chars; proxy for near-cap generation

def pct(vals, p):
    vals = sorted(vals)
    if not vals:
        return 0
    i = min(len(vals) - 1, max(0, int(p / 100 * len(vals))))
    return vals[i]

def main():
    # tag -> aggregate over all its think runs
    agg = defaultdict(lambda: dict(items=0, errs=0, long=0, wrong_long=0, ok=0,
                                   lens=[], lens_ok=[], lens_wrong=[]))
    per_task = defaultdict(dict)  # tag -> task -> row
    files = sorted(glob.glob(os.path.join(RES, "r_*_think*.json")))
    for f in files:
        fn = os.path.basename(f)
        # r_<tag>_<task>_think[_sK].json ; task may contain digits/underscore
        if not fn.startswith("r_") or "_think" not in fn:
            continue
        mid = fn[2:fn.index("_think")]
        m = TASK_RE.match(mid)
        if not m:
            continue
        tag, task = m.group(1), m.group(2)
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        rs = d.get("results") or []
        if not rs:
            continue
        t = agg[tag if tag in NAMES else tag]
        t["items"] += len(rs)
        t["errs"] += sum(1 for r in rs if r.get("err"))
        t["ok"] += sum(1 for r in rs if r.get("ok"))
        for r in rs:
            gl = r.get("gen_len") or 0
            t["lens"].append(gl)
            (t["lens_ok"] if r.get("ok") else t["lens_wrong"]).append(gl)
            if gl >= LONG:
                t["long"] += 1
                if not r.get("ok"):
                    t["wrong_long"] += 1
        per_task[tag][task] = dict(n=len(rs), acc=d.get("accuracy"),
                                   err=sum(1 for r in rs if r.get("err")),
                                   long=sum(1 for r in rs if (r.get("gen_len") or 0) >= LONG),
                                   p50=pct([r.get("gen_len") or 0 for r in rs], 50),
                                   p90=pct([r.get("gen_len") or 0 for r in rs], 90))
    rows = []
    for tag, t in agg.items():
        if t["items"] == 0:
            continue
        rows.append((t["ok"] / t["items"], tag, t))
    rows.sort(reverse=True)
    md = ["# 20261022 思考模式截断与失败模式（自动生成）", "",
          f"> 生成时间 {datetime.now().strftime('%F %H:%M')}；扫描 `~/bench/results/r_*_think*.json` 全量（含今晚新样本）。",
          f"> 长生成代理阈值：gen_len ≥ {LONG} 字符（约 12K+ token，逼近 14336 预算上限；gen_len 为字符数，~4 字符/token，",
          "> 属代理指标非精确 token 计数）。`错而长` = 答错且超阈值（大概率截断没写出 \boxed{}）。", "",
          "| 模型 | 覆盖 think 格子数 | 题次 | 平均acc | err率 | 长生成率 | 错而长率 | 中位 gen_len | p90 | 答对中位 | 答错中位 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, tag, t in rows:
        md.append(f"| {NAMES.get(tag, tag)} | {len(per_task[tag])} | {t['items']} | "
                  f"{t['ok']/t['items']*100:.1f}% | {t['errs']/t['items']*100:.1f}% | "
                  f"{t['long']/t['items']*100:.1f}% | {t['wrong_long']/t['items']*100:.1f}% | "
                  f"{pct(t['lens'],50)} | {pct(t['lens'],90)} | "
                  f"{pct(t['lens_ok'],50)} | {pct(t['lens_wrong'],50)} |")
    md += ["", "## 分任务明细（仅长生成率 ≥10% 或 err ≥5% 的格子）", "",
           "| 模型 | 任务 | n | acc | err | 长生成 | 中位 | p90 |", "|---|---|---|---|---|---|---|---|"]
    for tag, tasks in sorted(per_task.items(), key=lambda kv: -max((r['long']/r['n']) for r in kv[1].values())):
        for task, r in sorted(tasks.items(), key=lambda kv: -kv[1]["long"] / kv[1]["n"]):
            if r["long"] / r["n"] >= 0.10 or r["err"] / r["n"] >= 0.05:
                md.append(f"| {NAMES.get(tag, tag)} | {task} | {r['n']} | {r['acc']*100:.1f}% | "
                          f"{r['err']} | {r['long']} ({r['long']/r['n']*100:.0f}%) | {r['p50']} | {r['p90']} |")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(md) + "\n")

    # chart: per model, stacked bar of fraction ok / wrong-short / wrong-long + err
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels, ok_f, wrong_short_f, wrong_long_f, err_f = [], [], [], [], []
    for _, tag, t in rows:
        n = t["items"]
        labels.append(NAMES.get(tag, tag))
        ok_f.append(t["ok"] / n * 100)
        wrong_long_f.append(t["wrong_long"] / n * 100)
        err_f.append(t["errs"] / n * 100)
        wrong_short_f.append((n - t["ok"] - t["wrong_long"] - t["errs"]) / n * 100)
    y = range(len(labels))
    ax.barh(y, ok_f, color="#01665e", label="correct")
    ax.barh(y, wrong_short_f, left=ok_f, color="#bababa", label="wrong (short gen)")
    left2 = [a + b for a, b in zip(ok_f, wrong_short_f)]
    ax.barh(y, wrong_long_f, left=left2, color="#d95f02", label="wrong + near-cap gen (truncation proxy)")
    left3 = [a + b for a, b in zip(left2, wrong_long_f)]
    ax.barh(y, err_f, left=left3, color="#7b3294", label="request err")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("% of think-mode item-runs (all benchmarks pooled)")
    ax.set_title("Think-mode outcome decomposition (2026-10-22)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=170)
    print("wrote", OUT_MD)
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    main()
