#!/usr/bin/env python3
"""2026-10-22 night M3+M4: item-level bootstrap CIs for avg@k + pairwise 'real gap'
verdicts. Reads 20261022_night_pooled.json (written by analyze_night_var.py),
writes forest plot PNG + significance markdown. ASCII console output only."""
import json, os, random
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POOLED = os.path.join(ROOT, "results", "data_stats", "20261022_night_pooled.json")
OUT_PNG = os.path.join(ROOT, "results", "data_stats", "20261022_aime_forest.png")
OUT_MD = os.path.join(ROOT, "results", "data_stats", "20261022_significance.md")

NAMES = {
    "q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ", "q34bt": "Thinking-2507",
    "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "r18b": "R1-0528-8B",
    "k2nf4": "K2-Horizon-7B", "3827": "Qwen3.8-27B",
}
NBOOT = 10000
TOP_PAIRS_CAP = 6  # pairwise among top-N models by avg@k


def avgk_from_items(item_ok):
    """item_ok: {id: [ok,...]} all lists same length k -> avg@k"""
    k = min(len(v) for v in item_ok.values())
    tot = 0.0
    n = 0
    for v in item_ok.values():
        tot += sum(v[:k]) / k
        n += 1
    return tot / n if n else 0.0


def boot_ci(item_ok, nboot=NBOOT, seed=42):
    rng = random.Random(seed)
    ids = list(item_ok.keys())
    stats = []
    for _ in range(nboot):
        sample_ids = [rng.choice(ids) for _ in ids]
        stats.append(avgk_from_items({i: item_ok[i] for i in sample_ids}))
    stats.sort()
    lo = stats[int(0.025 * nboot)]
    hi = stats[int(0.975 * nboot) - 1]
    return lo, hi


def paired_boot_diff(a, b, nboot=NBOOT, seed=7):
    """same items, avg@k per boot resample; returns (diffs list)."""
    rng = random.Random(seed)
    ids = sorted(set(a) & set(b))
    da, db = [], []
    for _ in range(nboot):
        sel = [rng.choice(ids) for _ in ids]
        da.append(avgk_from_items({i: a[i] for i in sel}))
        db.append(avgk_from_items({i: b[i] for i in sel}))
    return [x - y for x, y in zip(da, db)]


def main():
    pooled = json.load(open(POOLED, encoding="utf-8"))
    tasks = ["aime24", "aime25"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    md = ["# 20261022 bootstrap 置信区间与两两显著性（自动生成）", "",
          f"> 生成时间 {datetime.now().strftime('%F %H:%M')}；item-level bootstrap {NBOOT} 次；",
          "> 判定规则：两模型 avg@k 差值的 95% bootstrap 区间不含 0 = 差距可信（真实差距），否则视为噪声。", ""]
    for ax, task in zip(axes, tasks):
        rows = []
        for tag, d in pooled.items():
            if task not in d or d[task].get("k", 0) < 2:
                continue
            samples = d[task]["samples"]
            ks = sorted(int(k) for k in samples)
            ids = set.intersection(*[set(samples[str(k)]["items"]) for k in ks])
            item_ok = {i: [samples[str(k)]["items"][i] for k in ks] for i in ids}
            est = avgk_from_items(item_ok)
            lo, hi = boot_ci(item_ok)
            rows.append((est, tag, d[task]["k"], len(ids), lo, hi, item_ok))
        rows.sort(reverse=True)
        ylabels = []
        for i, (est, tag, k, n, lo, hi, _) in enumerate(rows):
            ax.errorbar(est * 100, i, xerr=[[max(0, (est - lo) * 100)], [max(0, (hi - est) * 100)]],
                        fmt="o", capsize=3, color="#01665e", markersize=6)
            ylabels.append(f"{NAMES.get(tag, tag)} (k={k})")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
        ax.set_xlabel("avg@k (%) with 95% bootstrap CI")
        ax.set_title(task + f"  (n items={rows[0][3] if rows else 0})")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0, 100)
        # pairwise among top models
        md.append(f"## {task} 两两比较（按 avg@k 降序前 {min(TOP_PAIRS_CAP, len(rows))} 名）")
        md.append("")
        md.append("| 对比 | avg@k 差 (pp) | 95% CI (pp) | 判定 |")
        md.append("|---|---|---|---|")
        top = rows[:TOP_PAIRS_CAP]
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                ea, ta, ka, _, _, _, ia = top[i]
                eb, tb, kb, _, _, _, ib = top[j]
                # align to common k (min) and common items
                km = min(ka, kb)
                a = {x: v[:km] for x, v in ia.items()}
                b = {x: v[:km] for x, v in ib.items() if x in ia}
                a = {x: v for x, v in a.items() if x in b}
                diffs = paired_boot_diff(a, b)
                diffs.sort()
                dlo = diffs[int(0.025 * NBOOT)] * 100
                dhi = diffs[int(0.975 * NBOOT) - 1] * 100
                est = (avgk_from_items(a) - avgk_from_items(b)) * 100
                verdict = "真实差距" if dlo > 0 or dhi < 0 else "噪声（不可分）"
                md.append(f"| {NAMES.get(ta, ta)} vs {NAMES.get(tb, tb)} | {est:+.1f} | "
                          f"[{dlo:+.1f}, {dhi:+.1f}] | **{verdict}** |")
        md.append("")

    # ===== pooled aime24+aime25 (60 items): sharper resolution =====
    md.append("## aime24+25 合并池（60 题，双卷池化提分辨率）")
    md.append("")
    md.append("| 对比 | avg@k 差 (pp) | 95% CI (pp) | 判定 |")
    md.append("|---|---|---|---|")
    pool_rows = []
    for tag, d in pooled.items():
        per = {}
        for task in tasks:
            t = d.get(task)
            if not t or t.get("k", 0) < 2:
                per = None
                break
            ks = sorted(int(k) for k in t["samples"])
            ids = set.intersection(*[set(t["samples"][str(k)]["items"]) for k in ks])
            for i in ids:
                per[f"{task}:{i}"] = [t["samples"][str(k)]["items"][i] for k in ks]
        if per:
            k = min(len(v) for v in per.values())
            pool_rows.append((avgk_from_items(per), tag, k, per))
    pool_rows.sort(reverse=True)
    top = pool_rows[:TOP_PAIRS_CAP + 2]
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            ea, ta, _, ia = top[i]
            eb, tb, _, ib = top[j]
            km = min(min(len(v) for v in ia.values()), min(len(v) for v in ib.values()))
            a = {x: v[:km] for x, v in ia.items() if x in ib}
            b = {x: v[:km] for x, v in ib.items() if x in ia}
            diffs = paired_boot_diff(a, b)
            diffs.sort()
            dlo = diffs[int(0.025 * NBOOT)] * 100
            dhi = diffs[int(0.975 * NBOOT) - 1] * 100
            est = (avgk_from_items(a) - avgk_from_items(b)) * 100
            verdict = "真实差距" if dlo > 0 or dhi < 0 else "噪声（不可分）"
            md.append(f"| {NAMES.get(ta, ta)} vs {NAMES.get(tb, tb)} | {est:+.1f} | "
                      f"[{dlo:+.1f}, {dhi:+.1f}] | **{verdict}** |")
    md.append("")
    # forest figure for pooled estimates: append as third panel handled in fig above
    fig.suptitle("AIME think-mode avg@k with bootstrap 95% CI (2026-10-22 night)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=170, bbox_inches="tight")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", OUT_PNG)
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
