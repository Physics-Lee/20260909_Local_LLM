"""合并视图：左=2026-09-29 非思考/贪心（8 模型），右=2026-09-30 思考/官方采样（新增 5 模型）。
两面板共用任务轴（按平均分从易到难），Okabe-Ito 色盲安全配色，未测组合留空。
2026-10-08 中间版：43/49 格已实测（fill_suite 补全，见 code/eval/fill_missing_suite.sh），
缺 6 格：3827 思考的 MATH/CMATH/GSM8K（在跑）与 glm6b 的 MATH/AIME24/AIME25（待跑）。
数据源：README §六 + §六.5 + ~/bench/results/r_*.json（\\boxed{} 数值等价判分）。"""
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

LEFT = {  # 非思考 / 贪心（2026-09-29，README §六；2026-10 fill_suite 补全 20 格）
    "Qwen3.5-4B (BF16)":      [97.0, 92.7, 75.2, 68.7, 28.9, 30.0, 33.3],
    "Qwen3-8B (AWQ)":         [97.7, 91.0, 71.6, 53.0, 12.2, 23.3, 13.3],
    "Qwen3-14B (AWQ)":        [98.3, 90.7, 75.2, 61.4, 17.8, 20.0, 26.7],
    "Qwen3.8-27B (IQ3 GGUF)": [97.3, 93.7, 75.6, 72.3, 37.8, 20.0, 26.7],
    "K2-Horizon-7B (NF4)":    [87.0, 73.0, 69.6, 73.5, 28.9, 30.0, 20.0],
    "Qwen3.5-9B (NF4)":       [97.7, 92.3, 72.8, 67.5, 26.7, 30.0, 23.3],
    "Qwen3-4B (BF16)":        [97.0, 88.7, 70.0, 55.4, 15.6, 16.7, 16.7],
    "ChatGLM3-6B (NF4)":      [67.7, 50.7, None, 4.8, 0.0, None, None],
}
RIGHT = {  # 思考 / 官方采样（16K ctx、avg@1；2026-10 fill_suite 补全 23/29 格）
    "Qwen3-4B-Thinking-2507 (BF16)": [97.0, 94.3, 74.8, 68.7, 40.0, 46.7, 40.0],
    "R1-0528-Qwen3-8B (AWQ)":        [98.3, 92.0, 61.6, 42.2, 24.4, 30.0, 16.7],
    "Skywork-OR1-Math-7B (GGUF Q4)": [97.7, 88.3, 65.6, 55.4, 17.8, 26.7, 26.7],
    "Polaris-4B-Preview (BF16)":     [97.3, 92.3, 66.4, 55.4, 25.6, 30.0, 16.7],
    "Phi-4-reasoning-plus (AWQ)":    [92.7, 83.0, 48.4, 22.9, 6.7, 3.3, 3.3],
    # 以下为既有模型思考模式（q354bt 为 2026-09-30 补跑全套；14b/3827 2026-10 补全大部分）
    "Qwen3.5-4B (BF16, 思考)":    [94.0, 79.7, 68.0, 42.2, 16.7, 20.0, 20.0],
    "Qwen3-14B 思考 (AWQ)":       [98.3, 95.7, 72.4, 77.1, 50.0, 50.0, 50.0],
    "Qwen3.8-27B 思考 (IQ3)":     [None, None, None, 81.9, 53.3, 43.3, 33.3],
}
C_MODEL = ["#0072B2", "#D55E00", "#009E73", "#E69F00",
           "#56B4E9", "#CC79A7", "#F0E442", "#999999"]

fig, axes = plt.subplots(1, 2, figsize=(24, 9), dpi=150, sharey=True,
                         gridspec_kw={"wspace": 0.06})

def draw(ax, models, w, half):
    names = list(models)
    for i, m in enumerate(names):
        xs, ys = [], []
        for gi in range(len(TASKS)):
            v = models[m][gi]
            if v is not None:
                xs.append(gi + (i - half) * w)
                ys.append(v)
        ax.bar(xs, ys, width=w, color=C_MODEL[i], label=m)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom",
                    rotation=90, fontsize=6.8)
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels(TASKS, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)

draw(axes[0], LEFT, 0.11, 3.5)
axes[0].set_ylabel("准确率 (%)")
axes[0].set_title("非思考 / 贪心（2026-09-29 · 8 模型 · 已补全）", fontsize=12.5, pad=10)
axes[0].legend(loc="upper right", ncol=2, fontsize=7.6, frameon=False)

draw(axes[1], RIGHT, 0.11, 3.5)
axes[1].set_title("思考 / 官方采样（16K ctx、avg@1 · 补全 23/29，余 6 格在跑）", fontsize=12.5, pad=10)
axes[1].legend(loc="upper right", ncol=2, fontsize=7.0, frameon=False)
# 缺格：3827 思考的 CMATH/GSM8K/MATH 与 glm6b 的 MATH/AIME24/AIME25（fill_suite 续跑中，2026-10-08）

fig.suptitle("本地 LLM 数学基准总览 · RTX 4090 Laptop 16GB（左：非思考/贪心 | 右：思考/官方采样，未测留空）· 数据截至 2026-10-08",
             fontsize=15, y=0.985)
fig.text(0.99, 0.004,
         "判分：\\boxed{} 数值/sympy 等价；右图口径：temp=1.0, top_p=0.95, top_k=20, pp=1.5，max_tokens 10-14K，思考链超 16K 截断——"
         "Phi-4-reasoning-plus 严重截断（AIME 3.3），27B 思考经 llama.cpp 单 slot 补测（AMC83=81.9）；"
         "原始数据：~/bench/results/r_*.json 与 r_*_think.json",
         ha="right", va="bottom", fontsize=7, color="#666666")

plt.tight_layout(rect=(0, 0.03, 1, 0.96))
out = Path(__file__).with_name("20261008_scores_merged_two_panels_colorblind.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}")
