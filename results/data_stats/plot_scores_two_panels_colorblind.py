"""基准分数分组条形图（色盲友好 Okabe-Ito 配色版）。数据源：README §六 与 docs/20260921
笔记表3（非思考·贪心），docs/20260928_amc_aime_benchmark_note.html 表1（2026-09 实测）。"""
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

# 表1：主基准（非思考、贪心），4 模型 × 5 任务，单位 %
MAIN_MODELS = ["Qwen3.5-4B\n(BF16)", "Qwen3-8B\n(AWQ)", "Qwen3-14B\n(AWQ)", "Qwen3.8-27B\n(IQ3 GGUF)"]
MAIN_TASKS = ["GSM8K\n(300)", "MATH\n(250)", "AIME24\n(30)", "AIME25\n(30)", "CMATH\n(300)"]
MAIN_SCORES = {  # 每个任务下按 MAIN_MODELS 顺序
    "GSM8K\n(300)":  [92.7, 91.0, 90.7, 93.7],
    "MATH\n(250)":   [75.2, 71.6, 75.2, 75.6],
    "AIME24\n(30)":  [30.0, 23.3, 20.0, 20.0],
    "AIME25\n(30)":  [33.3, 13.3, 26.7, 26.7],
    "CMATH\n(300)":  [97.0, 97.7, 98.3, 97.3],
}

# 表2：AMC83 / AIME22-24（非思考、贪心，混合引擎路线），按 AMC 分排序
AMC_MODELS = ["K2-Horizon-7B\n(NF4)", "Qwen3.8-27B\n(IQ3 GGUF)", "Qwen3.5-4B\n(BF16)",
              "Qwen3.5-9B\n(NF4)", "Qwen3-14B\n(AWQ)", "Qwen3-4B\n(BF16)",
              "Qwen3-8B\n(AWQ)", "ChatGLM3-6B\n(NF4)"]
AMC83    = [73.5, 72.3, 68.7, 67.5, 61.4, 55.4, 53.0, 4.8]
AIME2224 = [28.9, 37.8, 28.9, 26.7, 17.8, 15.6, 12.2, 0.0]

# Okabe-Ito 色盲安全色板：blue / vermillion / bluish green / orange
C_TASK = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]
C_AMC, C_AIME = "#0072B2", "#D55E00"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.0), dpi=150,
                               gridspec_kw={"width_ratios": [5, 8]})

# --- 左图：主基准，x=任务，分组=模型 ---
n_m, n_t = len(MAIN_MODELS), len(MAIN_TASKS)
w = 0.19
for i, m in enumerate(MAIN_MODELS):
    xs = [t + (i - (n_m - 1) / 2) * w for t in range(n_t)]
    ys = [MAIN_SCORES[task][i] for task in MAIN_TASKS]
    ax1.bar(xs, ys, width=w, color=C_TASK[i], label=m)
    for x, y in zip(xs, ys):
        ax1.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom", rotation=90, fontsize=7.6)
ax1.set_xticks(range(n_t))
ax1.set_xticklabels(MAIN_TASKS, fontsize=9.5)
ax1.set_ylim(0, 115)
ax1.set_yticks(range(0, 101, 20))
ax1.set_ylabel("准确率 (%)")
ax1.set_title("主基准 · 非思考 / 贪心（4 模型 × 5 任务）", fontsize=12.5, pad=10)
ax1.grid(axis="y", alpha=0.25)
ax1.spines[["top", "right"]].set_visible(False)

# --- 右图：AMC83 / AIME22-24，x=模型，分组=任务 ---
n = len(AMC_MODELS)
w2 = 0.38
xs = range(n)
b1 = ax2.bar([x - w2 / 2 for x in xs], AMC83, width=w2, color=C_AMC, label="AMC83 (83 题)")
b2 = ax2.bar([x + w2 / 2 for x in xs], AIME2224, width=w2, color=C_AIME, label="AIME22-24 (90 题)")
for bars in (b1, b2):
    for r in bars:
        v = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8)
ax2.set_xticks(list(xs))
ax2.set_xticklabels(AMC_MODELS, fontsize=8.6)
ax2.set_ylim(0, 88)
ax2.set_yticks(range(0, 81, 20))
ax2.set_title("AMC83 / AIME22-24 · 非思考 / 贪心（8 模型，按 AMC 排序）", fontsize=12.5, pad=10)
ax2.legend(fontsize=9, loc="upper right")
ax2.grid(axis="y", alpha=0.25)
ax2.spines[["top", "right"]].set_visible(False)

fig.suptitle("本地 LLM 数学基准分数总览（RTX 4090 Laptop 16GB，2026-09 实测）", fontsize=15, y=0.99)
h1, l1 = ax1.get_legend_handles_labels()
fig.legend(h1, l1, loc="lower left", bbox_to_anchor=(0.02, 0.035), ncol=2,
           fontsize=8.5, frameon=False)
fig.text(0.99, 0.004,
         "数据：README §六 + docs/20260921、20260928 笔记实测（\\boxed{} 数值等价判分）；思考模式成绩解码口径不同，未列入",
         ha="right", va="bottom", fontsize=7.5, color="#666666")

plt.tight_layout(rect=(0, 0.12, 1, 0.97))
out = Path(__file__).with_name("20260929_scores_two_panels_colorblind.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
