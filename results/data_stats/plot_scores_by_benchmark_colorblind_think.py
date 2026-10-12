"""思考模式数学基准（2026-09-30 夜间 8 模型套件）：x=基准任务，组内槽位=模型（Okabe-Ito 配色）。
与 20260929_scores_by_benchmark_colorblind.png（非思考/贪心）互补，口径：思考模式 + 官方采样
（temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5），16K ctx / max_tokens 10-14K，avg@1。
数据源：~/bench/results/r_*_think.json（bench.py，\\boxed{} 数值等价判分）。"""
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
# 每模型 7 任务（None=未测/时间上限跳过）；见 suite_math_think.log 的 SKIP_CAP/SKIP_TIME
MODELS = {
    "Qwen3-4B-Thinking-2507 (BF16)": [97.0, 94.3, 74.8, 68.7, 40.0, 46.7, 40.0],
    "R1-0528-Qwen3-8B (AWQ)":        [98.3, 92.0, 61.6, 42.2, 24.4, 30.0, 16.7],
    "Skywork-OR1-Math-7B (GGUF Q4)": [None, None, None, None, None, 26.7, 26.7],
    "Polaris-4B-Preview (BF16)":     [None, None, None, None, None, 30.0, None],
    "Phi-4-reasoning-plus (AWQ)":    [None, None, None, None, None, 3.3, None],
    "Qwen3.5-4B (BF16, 思考参考)":   [94.0, 79.7, 68.0, 42.2, None, 20.0, 20.0],
}
C_MODEL = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#999999"]

fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
names = list(MODELS)
w = 0.13
for i, m in enumerate(names):
    xs, ys = [], []
    for gi in range(len(TASKS)):
        v = MODELS[m][gi]
        if v is not None:
            xs.append(gi + (i - 2.5) * w)
            ys.append(v)
    ax.bar(xs, ys, width=w, color=C_MODEL[i], label=m)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom", rotation=90, fontsize=7.5)

ax.set_xticks(range(len(TASKS)))
ax.set_xticklabels(TASKS, fontsize=9.5)
ax.set_ylim(0, 116)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("准确率 (%)")
ax.set_xlabel("基准（Benchmark）", fontsize=10.5, labelpad=6)
ax.set_title("本地 LLM 数学基准 · 思考模式/官方采样 · 2026-09-30 新增 8 模型（x=基准、色=模型，未测留空；RTX 4090 Laptop 16GB，16K ctx）",
             fontsize=13.5, pad=12)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
           bbox_to_anchor=(0.02, 0.035), ncol=3, fontsize=8.5, frameon=False)
fig.text(0.99, 0.004,
         "口径：思考模式 avg@1 + 官方采样（t=1.0/top_p 0.95/top_k 20/pp 1.5），max_tokens 10-14K；思考链超 16K 截断——Phi-4-reasoning-plus 因思维链超长严重截断（AIME24 仅 3.3），"
         "DeepScaleR-1.5B 疑似模板 think 预填缺失（成绩不可信，未列入）；同口径既有参考：Qwen3-14B 思考 AIME24=50.0、Qwen3.8-27B=43.3、Qwen3.5-4B=20.0（r_*_aime24_think.json；旧文 70.0 系笔误）。未测=夜间时间上限跳过（GGUF/14B 吞吐 ~100 t/s）。",
         ha="right", va="bottom", fontsize=7, color="#666666")

plt.tight_layout(rect=(0, 0.12, 1, 1))
out = Path(__file__).with_name("20260930_scores_by_benchmark_colorblind_think.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
