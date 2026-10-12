"""统一视图（2026-10-08 起，最终交付设计）：13 模型 × 7 benchmark × 2 种测试方法，单面板。
- x 轴 = 13 个模型组（并集：8 个贪心套件模型 + 5 个原生思考模型，双模的 Qwen3.5-4B/14B/27B 各占一组）
- 每组 14 柱 = 7 benchmark（Okabe-Ito 配色）× 2 方法（贪心=实心，思考/官方采样=斜纹 hatch）
- 贪心列 AMC83/AIME22-24 沿用 9-29 口径的 _en 任务值；思考列 16K ctx 官方采样
- 中间版 104/182（fill_suite + fill_suite_ext 补全中）；3827 贪心 AIME24/25 为 9 月污染旧值（重跑中）
数据源：~/bench/results/r_*.json（\\boxed{} 数值等价判分）。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

for name in ("Microsoft YaHei", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

TASKS = ["CMATH\n(300)", "GSM8K\n(300)", "MATH\n(250)", "AMC83\n(83)",
         "AIME22-24\n(90)", "AIME24\n(30)", "AIME25\n(30)"]
G = "贪心"; T = "思考"
MODELS = [  # (显示名, 贪心[7], 思考[7])；None=未测/在跑
    ("Qwen3.5-4B\n(BF16)",        [97.0, 92.7, 75.2, 68.7, 28.9, 30.0, 33.3], [94.0, 79.7, 68.0, 42.2, 16.7, 20.0, 20.0]),
    ("Qwen3-4B\n(BF16)",          [97.0, 88.7, 70.0, 55.4, 15.6, 16.7, 16.7], [None]*7),
    ("Qwen3-8B\n(AWQ)",           [97.7, 91.0, 71.6, 53.0, 12.2, 23.3, 13.3], [None]*7),
    ("Qwen3-14B\n(AWQ)",          [98.3, 90.7, 75.2, 61.4, 17.8, 20.0, 26.7], [98.3, 95.7, 72.4, 77.1, 50.0, 50.0, 50.0]),
    ("Qwen3.8-27B\n(IQ3 GGUF)",   [97.3, 93.7, 75.6, 72.3, 37.8, 20.0, 26.7], [None, None, None, 81.9, 53.3, 43.3, 33.3]),
    ("Qwen3.5-9B\n(NF4)",         [97.7, 92.3, 72.8, 67.5, 26.7, 30.0, 23.3], [None]*7),
    ("K2-Horizon-7B\n(NF4)",      [87.0, 73.0, 69.6, 73.5, 28.9, 30.0, 20.0], [None]*7),
    ("ChatGLM3-6B\n(NF4)",        [67.7, 50.7, None, 4.8, 0.0, None, None],   [None]*7),
    ("Qwen3-4B-Thinking\n-2507 (BF16)", [None]*7,                              [97.0, 94.3, 74.8, 68.7, 40.0, 46.7, 40.0]),
    ("R1-0528-Qwen3-8B\n(AWQ)",   [None]*7,                                    [98.3, 92.0, 61.6, 42.2, 24.4, 30.0, 16.7]),
    ("Skywork-OR1\n-Math-7B (Q4)", [None]*7,                                   [97.7, 88.3, 65.6, 55.4, 17.8, 26.7, 26.7]),
    ("Polaris-4B\n(BF16)",        [None]*7,                                    [97.3, 92.3, 66.4, 55.4, 25.6, 30.0, 16.7]),
    ("Phi-4-reasoning\n-plus (AWQ)", [None]*7,                                 [92.7, 83.0, 48.4, 22.9, 6.7, 3.3, 3.3]),
]
C_TASK = ["#0072B2", "#D55E00", "#009E73", "#E69F00",
          "#56B4E9", "#CC79A7", "#F0E442"]
W = 0.052          # 单柱宽
GROUP = 14 * W + 0.22

fig, ax = plt.subplots(figsize=(30, 10.5), dpi=150)
x_centers = []
for mi, (name, greedy, think) in enumerate(MODELS):
    x = mi * GROUP
    for gi in range(7):
        for mode, series in ((0, greedy), (1, think)):
            v = series[gi]
            if v is None:
                continue
            bx = x + (gi * 2 + mode - 6.5) * W
            ax.bar(bx, v, width=W * 0.92, color=C_TASK[gi],
                   hatch="///" if mode else "", edgecolor="#333333" if mode else "none",
                   linewidth=0.4)
            ax.text(bx, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                    rotation=90, fontsize=6.2)
    x_centers.append(x)

ax.set_xticks(x_centers)
ax.set_xticklabels([m[0] for m in MODELS], fontsize=8.8)
ax.set_ylim(0, 116)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("准确率 (%)", fontsize=11)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

handles = [Patch(facecolor=C_TASK[i], label=TASKS[i].replace("\n", " ")) for i in range(7)]
handles += [Patch(facecolor="#BBBBBB", label=f"{G}（temp=0，实心）"),
            Patch(facecolor="#DDDDDD", hatch="///", edgecolor="#333333", label=f"{T}（官方采样，斜纹）")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.10),
          ncol=9, fontsize=9.5, frameon=False)

fig.suptitle("本地 LLM 数学基准总览 · RTX 4090 Laptop 16GB · 13 模型 × 7 benchmark × 2 方法 · 数据截至 2026-10-08（104/182，未测留空）",
             fontsize=15.5, y=0.995)
fig.text(0.99, 0.004,
         "判分：\\boxed{} 数值/sympy 等价；贪心列 AMC83/AIME22-24 为 _en 任务口径（9-29 套件）；思考列 16K ctx、temp=1.0/top_p=0.95/pp=1.5，思考链超限截断；"
         "3827 贪心 AIME24/25 为 9 月旧值（高错误率，重跑中）；思考模型贪心列将因重复循环+小预算普遍接近 0（README 坑6）；原始数据：~/bench/results/",
         ha="right", va="bottom", fontsize=7, color="#666666")

plt.subplots_adjust(bottom=0.09, top=0.85)
out = Path(__file__).with_name("20261008_scores_unified_13x7x2.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
