"""基准分数合并视图（色盲友好 Okabe-Ito 配色版，按基准分组）：x=benchmark 任务，
组内槽位=模型（颜色区分），未测组合留空。数据源同 plot_scores_by_benchmark.py。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("Microsoft YaHei", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

TASKS = ["CMATH\n(300)", "GSM8K\n(300)", "MATH\n(250)", "AMC83\n(83)",
         "AIME22-24\n(90)", "AIME24\n(30)", "AIME25\n(30)"]
# 任务顺序：按平均分从易到难（CMATH 97+ → GSM8K 92 → MATH 75 → AMC83 64 → AIME 三组 21-25 相近、按年份）。
# 每模型 7 个任务分数（None = 未测，留空）；4 个 Qwen 模型全测，其余仅 AMC83 + AIME22-24。
MODELS = {
    "Qwen3.5-4B (BF16)":      [97.0, 92.7, 75.2, 68.7, 28.9, 30.0, 33.3],
    "Qwen3-8B (AWQ)":         [97.7, 91.0, 71.6, 53.0, 12.2, 23.3, 13.3],
    "Qwen3-14B (AWQ)":        [98.3, 90.7, 75.2, 61.4, 17.8, 20.0, 26.7],
    "Qwen3.8-27B (IQ3 GGUF)": [97.3, 93.7, 75.6, 72.3, 37.8, 20.0, 26.7],
    "K2-Horizon-7B (NF4)":    [None, None, None, 73.5, 28.9, None, None],
    "Qwen3.5-9B (NF4)":       [None, None, None, 67.5, 26.7, None, None],
    "Qwen3-4B (BF16)":        [None, None, None, 55.4, 15.6, None, None],
    "ChatGLM3-6B (NF4)":      [None, None, None, 4.8, 0.0, None, None],
}
# Okabe-Ito 色盲安全色板：blue / vermillion / bluish green / orange / sky blue / reddish purple / yellow / grey（代 black）
C_MODEL = ["#0072B2", "#D55E00", "#009E73", "#E69F00",
           "#56B4E9", "#CC79A7", "#F0E442", "#999999"]

fig, ax = plt.subplots(figsize=(16, 8), dpi=150)

names = list(MODELS)
w = 0.11
for i, m in enumerate(names):
    xs, ys = [], []
    for gi in range(len(TASKS)):
        v = MODELS[m][gi]
        if v is not None:
            xs.append(gi + (i - 3.5) * w)
            ys.append(v)
    ax.bar(xs, ys, width=w, color=C_MODEL[i], label=m)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom", rotation=90, fontsize=7.3)

# AMC83 与 AIME22-24 两组 8 模型全测（位于横轴中部），两侧虚线标出该区段
ax.axvline(2.5, color="#bbbbbb", ls=":", lw=1.2)
ax.axvline(4.5, color="#bbbbbb", ls=":", lw=1.2)
ax.text(3.5, 111, "8 模型全测", ha="center", fontsize=9, color="#888888")

ax.set_xticks(range(len(TASKS)))
ax.set_xticklabels(TASKS, fontsize=9.5)
ax.set_ylim(0, 116)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("准确率 (%)")
ax.set_xlabel("基准（Benchmark）", fontsize=10.5, labelpad=6)
ax.set_title("本地 LLM 数学基准分数总览 · 非思考 / 贪心（x=基准、色=模型，未测留空；RTX 4090 Laptop 16GB，2026-09 实测）",
             fontsize=14, pad=12)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
           bbox_to_anchor=(0.02, 0.035), ncol=4, fontsize=8.5, frameon=False)
fig.text(0.99, 0.004,
         "数据：README §六 + docs/20260921、20260928 笔记实测（\\boxed{} 数值等价判分）；横轴按平均分从易到难，AIME 三组难度相近按年份排；思考模式成绩未列入",
         ha="right", va="bottom", fontsize=7.5, color="#666666")

plt.tight_layout(rect=(0, 0.12, 1, 1))
out = Path(__file__).with_name("20260929_scores_by_benchmark_colorblind.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
