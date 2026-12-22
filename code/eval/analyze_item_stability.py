#!/usr/bin/env python3
"""20261022 night add-on: item-level stability across samples (which problems flip).

For each model with k>=2 samples on a task, per item: fraction of samples correct.
Stable-correct (frac==1), stable-wrong (frac==0), flip (0<frac<1).
Also identifies the most-flipped items pooled across models. Reads pooled json.
Output: results/data_stats/20261022_item_stability.md. ASCII console only.
"""
import json, os
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POOLED = os.path.join(ROOT, "results", "data_stats", "20261022_night_pooled.json")
OUT = os.path.join(ROOT, "results", "data_stats", "20261022_item_stability.md")

NAMES = {"q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ", "q34bt": "Thinking-2507",
         "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "r18b": "R1-0528-8B",
         "k2nf4": "K2-Horizon-7B", "3827": "Qwen3.8-27B"}


def main():
    pooled = json.load(open(POOLED, encoding="utf-8"))
    md = ["# 20261022 题目级采样稳定性（自动生成，勿手改）", "",
          f"> 生成时间 {datetime.now().strftime('%F %H:%M')}。翻转 = 同一题在 k 次采样中既对又错；",
          "> 稳对 = k 次全对；稳错 = k 次全错。\"掷硬币题\"比例越高，单次跑分越不可信。", ""]
    flip_pool = defaultdict(list)  # task -> [(item, frac, model)]
    for task in ["aime24", "aime25"]:
        md.append(f"## {task}")
        md.append("")
        md.append("| 模型 | k | 题数 | 稳对 | 翻转 | 稳错 | 翻转率 | 单次跑分最多虚报/漏报 |")
        md.append("|---|---|---|---|---|---|---|---|")
        rows = []
        for tag, d in pooled.items():
            t = d.get(task)
            if not t or t.get("k", 0) < 2:
                continue
            ks = sorted(int(k) for k in t["samples"])
            ids = set.intersection(*[set(t["samples"][str(k)]["items"]) for k in ks])
            k = t["k"]
            stable_ok = flip = stable_wrong = 0
            for i in ids:
                v = [t["samples"][str(kk)]["items"][i] for kk in ks]
                fr = sum(v) / k
                if fr == 1.0:
                    stable_ok += 1
                elif fr == 0.0:
                    stable_wrong += 1
                else:
                    flip += 1
                    flip_pool[task].append((i, fr, NAMES.get(tag, tag)))
            # worst-case single-run distortion: best possible run vs worst possible
            accs = [t["samples"][str(kk)]["acc"] for kk in ks]
            spread = (max(accs) - min(accs)) * 100
            rows.append((flip / len(ids), f"| {NAMES.get(tag, tag)} | {k} | {len(ids)} | "
                        f"{stable_ok} | {flip} | {stable_wrong} | {flip/len(ids)*100:.0f}% | "
                        f"±{spread/2:.1f}pp |"))
        for _, r in sorted(rows, reverse=True):
            md.append(r)
        md.append("")
    md.append("## 高频翻转题（被 ≥2 个模型翻转的题号，翻转越多越是\"边界题\"）")
    md.append("")
    for task, fl in flip_pool.items():
        cnt = defaultdict(int)
        for i, fr, m in fl:
            cnt[i] += 1
        hot = {i: c for i, c in cnt.items() if c >= 2}
        if hot:
            s = "、".join(f"{i}(×{c})" for i, c in sorted(hot.items(), key=lambda kv: -kv[1]))
            md.append(f"- **{task}**：{s}")
    md.append("")
    md.append("- 解读：翻转题集中在少数\"边界难度\"题目上；这些题的对错基本由采样运气（思维链走到哪条岔路）"
              "决定。模型间 avg@k 差距小于翻转率时，排名无意义——与 bootstrap CI 结论互为印证。")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
