"""基准分数合并视图（色盲友好 Okabe-Ito 配色版）：两张分数表（主基准 5 任务 +
AMC83/AIME22-24）合成一张分组条形图，x=模型、组内槽位=任务，未测组合留空。
数据源同 plot_scores_by_model.py。"""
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

TASKS = ["GSM8K\n(300)", "MATH\n(250)", "AIME24\n(30)", "AIME25\n(30)",
         "CMATH\n(300)", "AMC83\n(83)", "AIME22-24\n(90)"]
# 每模型 7 个任务分数（None = 未测，留空）；前 4 个模型全测，后 4 个仅 AMC83 + AIME22-24
DATA = {
    "Qwen3.5-4B\n(BF16)":       [92.7, 75.2, 30.0, 33.3, 97.0, 68.7, 28.9],
    "Qwen3-8B\n(AWQ)":          [91.0, 71.6, 23.3, 13.3, 97.7, 53.0, 12.2],
    "Qwen3-14B\n(AWQ)":         [90.7, 75.2, 20.0, 26.7, 98.3, 61.4, 17.8],
    "Qwen3.8-27B\n(IQ3 GGUF)":  [93.7, 75.6, 20.0, 26.7, 97.3, 72.3, 37.8],
    "K2-Horizon-7B\n(NF4)":     [None, None, None, None, None, 73.5, 28.9],
    "Qwen3.5-9B\n(NF4)":        [None, None, None, None, None, 67.5, 26.7],
    "Qwen3-4B\n(BF16)":         [None, None, None, None, None, 55.4, 15.6],
    "ChatGLM3-6B\n(NF4)":       [None, None, None, None, None, 4.8, 0.0],
}
LEGEND_TASKS = [t.replace("\n", " ") for t in TASKS]
# Okabe-Ito 色盲安全色板 7 色：blue / vermillion / bluish green / orange / sky blue / reddish purple / yellow
C_TASK = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442"]

fig, ax = plt.subplots(figsize=(16, 8), dpi=150)

models = list(DATA)
w = 0.11
for j, task in enumerate(TASKS):
    xs, ys = [], []
    for gi, m in enumerate(models):
        v = DATA[m][j]
        if v is not None:
            xs.append(gi + (j - 3) * w)
            ys.append(v)
    ax.bar(xs, ys, width=w, color=C_TASK[j], label=LEGEND_TASKS[j])
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom", rotation=90, fontsize=7.3)

# 前 4 个模型全测、后 4 个仅 AMC/AIME22-24，虚线分隔
ax.axvline(4.5, color="#bbbbbb", ls=":", lw=1.2)
ax.text(1.5, 110, "7 项全测", ha="center", fontsize=9, color="#888888")
ax.text(5.5, 110, "仅 AMC83 + AIME22-24", ha="center", fontsize=9, color="#888888")

ax.set_xticks(range(len(models)))
ax.set_xticklabels(models, fontsize=9)
ax.set_ylim(0, 116)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("准确率 (%)")
ax.set_title("本地 LLM 数学基准分数总览 · 非思考 / 贪心（合并视图，未测留空；RTX 4090 Laptop 16GB，2026-09 实测）",
             fontsize=14, pad=12)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
           bbox_to_anchor=(0.02, 0.03), ncol=7, fontsize=8.5, frameon=False)
fig.text(0.99, 0.004,
         "数据：README §六 + docs/20260921、20260928 笔记实测（\\boxed{} 数值等价判分）；思考模式成绩解码口径不同，未列入",
         ha="right", va="bottom", fontsize=7.5, color="#666666")

plt.tight_layout(rect=(0, 0.10, 1, 1))
out = Path(__file__).with_name("20260929_scores_by_model_colorblind.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
