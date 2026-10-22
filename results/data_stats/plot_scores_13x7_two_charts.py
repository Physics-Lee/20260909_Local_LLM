"""最终交付（2026-10-08 定稿设计）：两张独立图，各 13 模型 × 7 benchmark。
图1 贪心（temp=0，AMC83/AIME22-24 为 9-29 套件 _en 口径）；图2 思考/官方采样（16K ctx）。
xlabel=benchmark，ylabel=score(%)，legend=13 模型（Science/AAAS 期刊配色：ggsci 10 色 + 3 同风格补充）。
模型顺序：按本图 MATH-250 成绩降序（两张图各自排序，图例随柱序）。
182/182 格全部实测（fill 套件 + 手动守护补全，2026-10-19）。
数据源：~/bench/results/r_*.json（\\boxed{} 数值等价判分）。"""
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
MODELS = ["Qwen3.5-4B (BF16)", "Qwen3-4B (BF16)", "Qwen3-8B (AWQ)",
          "Qwen3-14B (AWQ)", "Qwen3.8-27B (IQ3 GGUF)", "Qwen3.5-9B (NF4)",
          "K2-Horizon-7B (NF4)", "ChatGLM3-6B (NF4)",
          "Qwen3-4B-Thinking-2507 (BF16)", "R1-0528-Qwen3-8B (AWQ)",
          "Skywork-OR1-Math-7B (Q4)", "Polaris-4B-Preview (BF16)",
          "Phi-4-reasoning-plus (AWQ)"]
# Science/AAAS 配色（ggsci pal_aaas 10 色 + 橙/天蓝/棕 3 补充）。色相相近的对（红/深红、紫/堇、绿/青绿、灰/黑）
# 已按两张图各自的 MATH 降序邻接关系错开（见 2026-10-19 排布核算）。
C13 = ["#3B4992", "#E18727", "#A20056", "#008B45", "#EE0000",
       "#7E6148", "#BB0021", "#1B1919", "#008280", "#631879",
       "#808180", "#5F559B", "#4DBBD5"]

GREEDY = [
    [97.0, 92.7, 75.2, 68.7, 28.9, 30.0, 33.3],
    [97.0, 88.7, 70.0, 55.4, 15.6, 16.7, 16.7],
    [97.7, 91.0, 71.6, 53.0, 12.2, 23.3, 13.3],
    [98.3, 90.7, 75.2, 61.4, 17.8, 20.0, 26.7],
    [97.3, 93.7, 75.6, 72.3, 37.8, 13.3, 20.0],
    [97.7, 92.3, 72.8, 67.5, 26.7, 30.0, 23.3],
    [87.0, 73.0, 69.6, 73.5, 28.9, 30.0, 20.0],
    [67.7, 50.7, 14.0, 4.8, 0.0, 0.0, 0.0],
    [95.3, 82.0, 52.8, 20.5, 0.0, 6.7, 6.7],
    [95.3, 74.7, 41.2, 24.1, 1.1, 3.3, 0.0],
    [94.3, 78.7, 49.2, 14.5, 2.2, 6.7, 6.7],
    [97.7, 89.7, 72.0, 55.4, 18.9, 16.7, 16.7],
    [26.3, 46.0, 19.6, 14.5, 2.2, 0.0, 3.3],
]
THINK = [
    [94.0, 79.7, 68.0, 42.2, 16.7, 20.0, 20.0],
    [97.0, 93.3, 73.2, 72.3, 50.0, 56.7, 56.7],
    [97.3, 97.0, 69.6, 74.7, 47.8, 46.7, 43.3],
    [98.3, 95.7, 72.4, 77.1, 50.0, 50.0, 50.0],
    [93.0, 80.7, 81.2, 81.9, 53.3, 43.3, 33.3],
    [90.7, 67.7, 49.2, 16.9, 7.8, 6.7, 3.3],
    [88.3, 77.3, 72.0, 78.3, 51.1, 60.0, 53.3],
    [68.0, 47.3, 14.8, 3.6, 1.1, 3.3, 0.0],
    [97.0, 94.3, 74.8, 68.7, 40.0, 46.7, 40.0],
    [98.3, 92.0, 61.6, 42.2, 24.4, 30.0, 16.7],
    [97.7, 88.3, 65.6, 55.4, 17.8, 26.7, 26.7],
    [97.3, 92.3, 66.4, 55.4, 25.6, 30.0, 16.7],
    [92.7, 83.0, 48.4, 22.9, 6.7, 3.3, 3.3],
]

def draw(matrix, title, subtitle, out_name, footnote):
    fig, ax = plt.subplots(figsize=(20, 10), dpi=150)
    w = 0.072
    half = 6.0
    order = sorted(range(len(MODELS)), key=lambda i: -matrix[i][2])  # 按 MATH-250 降序
    for slot, i in enumerate(order):
        xs, ys = [], []
        for gi, v in enumerate(matrix[i]):
            if v is None:
                continue
            xs.append(gi + (slot - half) * w)
            ys.append(v)
        ax.bar(xs, ys, width=w * 0.9, color=C13[i], label=MODELS[i], edgecolor="none")
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.2, f"{y:.1f}", ha="center", va="bottom",
                    rotation=90, fontsize=6.2)
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels(TASKS, fontsize=11)
    ax.set_xlabel("Benchmark", fontsize=12.5)
    ax.set_ylabel("Score (%)", fontsize=12.5)
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", fontsize=13.5, pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5,
              fontsize=9.5, frameon=False)
    fig.suptitle("本地 LLM 数学基准 · RTX 4090 Laptop 16GB", fontsize=15.5, y=0.995)
    fig.text(0.99, 0.004, footnote, ha="right", va="bottom",
             fontsize=7, color="#666666")
    plt.subplots_adjust(bottom=0.24, top=0.84)
    out = Path(__file__).with_name(out_name)
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out.name}")

draw(GREEDY,
     "非思考 / 贪心解码（temp=0）· 13 模型 × 7 benchmark",
     "贪心套件口径：AMC83/AIME22-24 为英文任务；模型按 MATH-250 降序；数据截至 2026-10-19（91/91 全部实测）",
     "20261019_scores_greedy_13x7.png",
     "判分：\\boxed{} 数值/sympy 等价；max_tokens 1024-4096 按任务；Qwen3.8-27B 贪心 AIME24/25 为 2026-10 重测值 13.3/20.0（9 月旧档 80%/73% 系批量请求错误，作废）；"
     "思考模型的贪心列因重复循环+小预算截断普遍接近 0（README 坑6）；原始数据：~/bench/results/r_*.json")

draw(THINK,
     "思考 / 官方采样（temp=1.0, top_p=0.95, pp=1.5）· 13 模型 × 7 benchmark",
     "16K ctx、avg@1；模型按 MATH-250 降序；数据截至 2026-10-19（91/91 全部实测）",
     "20261019_scores_think_13x7.png",
     "判分：\\boxed{} 数值/sympy 等价；max_tokens 10-14K，思考链超 16K 截断（Phi-4R 受影响最重）；"
     "27B 经 llama.cpp 单 slot 补测；原始数据：~/bench/results/r_*_think.json")
