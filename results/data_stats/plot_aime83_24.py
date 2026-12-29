"""aime83_24.jsonl 每年题数条形图。数据源: ~/bench/tasks/aime83_24.jsonl (id 内嵌年份)。"""
import json, os, re
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("Microsoft YaHei", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

counts = Counter()
RESULTS = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")
with open(os.path.join(os.path.dirname(RESULTS), "tasks", "aime83_24.jsonl"), encoding="utf-8") as f:
    for line in f:
        y = int(re.match(r'aime83_24-(\d{4})-', json.loads(line)["id"]).group(1))
        counts[y] += 1

years = sorted(counts)
vals = [counts[y] for y in years]
# 1983-1999 每年一卷(15 题); 2000 起每年 I/II 两卷(30 题), 用颜色区分两个时期
colors = ["#4C78A8" if y < 2000 else "#E45756" for y in years]

fig, ax = plt.subplots(figsize=(14, 5.5), dpi=150)
bars = ax.bar([str(y) for y in years], vals, color=colors, width=0.72)
ax.bar_label(bars, fontsize=7.5, padding=1.5)

ax.set_title("AIME 1983–2023 每年题数（aime83_24.jsonl，共 918 题）", fontsize=14, pad=12)
ax.set_xlabel("年份")
ax.set_ylabel("题数")
ax.set_ylim(0, 34)
ax.axhline(15, color="#4C78A8", lw=0.8, ls="--", alpha=0.6)
ax.axhline(30, color="#E45756", lw=0.8, ls="--", alpha=0.6)
ax.text(0.2, 15.4, "单卷满分 15", fontsize=8, color="#4C78A8")
ax.text(0.2, 30.4, "两卷满分 30", fontsize=8, color="#E45756")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#4C78A8"), plt.Rectangle((0, 0), 1, 1, fc="#E45756")],
          labels=["1983–1999（每年一卷）", "2000–2023（每年 I/II 两卷）"], loc="lower right", fontsize=9)
ax.tick_params(axis="x", rotation=90, labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig("aime83_24_by_year.png", bbox_inches="tight")
print("saved aime83_24_by_year.png;", sum(vals), "items")
