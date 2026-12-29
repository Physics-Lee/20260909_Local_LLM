"""各模型评测结果数堆叠条形图。数据源: ~/bench/results/（WSL），按路线（API / transformers2 / K2 初版）堆叠。"""
import os
from collections import Counter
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

RESULTS = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")

# 模型 key（文件名前缀，含下划线的排前面避免误匹配）→ 显示名
MODELS = {
    "q35_9b": "Qwen3.5-9B†",
    "q3_4b":  "Qwen3-4B†",
    "354b":   "Qwen3.5-4B",
    "glm6b":  "GLM-6B",
    "k2nf4":  "Kimi-K2-NF4",
    "opt6b":  "OPT-6.7B",
    "3827":   "Qwen3.8-27B\n(IQ3 GGUF)",
    "14b":    "Qwen3-14B-AWQ",
    "8b":     "Qwen3-8B-AWQ",
}

def match_model(stem):
    """r_ 前缀去掉后按已知模型 key 匹配（带下划线的 key 优先）。"""
    body = stem[2:] if stem.startswith("r_") else stem
    for key in sorted(MODELS, key=len, reverse=True):
        if body == key or body.startswith(key + "_"):
            return key
    return None

api, tf2 = Counter(), Counter()
for f in os.listdir(RESULTS):
    if f.startswith("r_") and f.endswith(".json"):
        m = match_model(f[:-5])
        if m:
            api[m] += 1
for f in os.listdir(os.path.join(RESULTS, "tf_results")):
    if f.endswith(".json"):
        m = match_model(f[:-5])
        if m:
            tf2[m] += 1
k2_init = sum(1 for f in os.listdir(os.path.join(RESULTS, "k2_results")) if f.endswith(".json"))

order = sorted(MODELS, key=lambda k: -(api[k] + tf2[k] + (k2_init if k == "k2nf4" else 0)))
names = [MODELS[k] for k in order]
a = [api[k] for k in order]
b = [tf2[k] for k in order]
c = [k2_init if k == "k2nf4" else 0 for k in order]
total = sum(a) + sum(b) + sum(c)

C_API, C_TF2, C_K2 = "#4C78A8", "#E45756", "#9D9D9D"
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
bars1 = ax.bar(names, a, color=C_API, width=0.62, label="bench.py API 路线（vLLM / llama.cpp）")
bars2 = ax.bar(names, b, bottom=a, color=C_TF2, width=0.62, label="bench_transformers2 路线")
bot = [x + y for x, y in zip(a, b)]
bars3 = ax.bar(names, c, bottom=bot, color=C_K2, width=0.62, label="K2 初版（bench_transformers，硬编码）")
for i, (x, y, z) in enumerate(zip(a, b, c)):
    ax.text(i, x + y + z + 0.25, str(x + y + z), ha="center", fontsize=10, fontweight="bold")
    if x and y:
        ax.text(i, x / 2, str(x), ha="center", va="center", fontsize=8.5, color="white")
        ax.text(i, x + y / 2, str(y), ha="center", va="center", fontsize=8.5, color="white")
    elif x:
        ax.text(i, x / 2, str(x), ha="center", va="center", fontsize=8.5, color="white")

ax.set_title(f"各模型评测结果数（~/bench/results，共 {total} 个 JSON，2026-09-29）", fontsize=14, pad=12)
ax.set_ylabel("结果文件数")
ax.set_ylim(0, max(a[i] + b[i] + c[i] for i in range(len(a))) + 2.5)
ax.legend(loc="upper right", fontsize=9)
ax.tick_params(axis="x", labelsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
fig.text(0.99, 0.01, "† 仅试跑未正式评测；Qwen3.5-4B 含 1 个 avg@4 聚合与 1 个 fail19 重采样，GLM-6B 含 1 个 gsm30 冒烟测试",
         ha="right", fontsize=7.5, color="#666666")

plt.tight_layout()
out = Path(__file__).with_name("20260929_exp_counts_by_model.png")
plt.savefig(out, bbox_inches="tight")
print(f"saved {out.name}; total={total} (api={sum(a)}, tf2={sum(b)}, k2_init={sum(c)})")
for k in order:
    print(f"  {MODELS[k]:<22} api={api[k]:>2} tf2={tf2[k]:>2} k2init={k2_init if k == 'k2nf4' else 0}")
