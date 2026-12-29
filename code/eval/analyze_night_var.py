#!/usr/bin/env python3
"""2026-10-22 night variance study: pool all AIME think-mode samples (s1..s4)
into per-model avg@k / pass@k / spread tables.

Reads r_<tag>_<task>_think.json (=s1) and r_<tag>_<task>_think_s<k>.json from the
WSL bench results dir (forward-slash UNC path), writes a UTF-8 Markdown matrix
plus a machine-readable pooled dump for downstream bootstrap scripts.
Console output ASCII only (Windows console garbles CJK).
"""
import glob, json, os, re, sys
from collections import defaultdict
from datetime import datetime

RES = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_MD = os.path.join(ROOT, "results", "data_stats", "20261022_night_var_matrix.md")
OUT_JSON = os.path.join(ROOT, "results", "data_stats", "20261022_night_pooled.json")

NAMES = {
    "q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ", "q34bt": "Qwen3-4B-Thinking-2507",
    "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "r18b": "R1-0528-Qwen3-8B",
    "k2nf4": "K2-Horizon-7B (NF4)", "3827": "Qwen3.8-27B (IQ3)",
    "q354bt": "Qwen3.5-4B", "dsr15": "DeepScaleR-1.5B", "sky7b": "Skywork-OR1-Math-7B",
    "phi4r": "Phi-4-reasoning-plus", "glm6b": "ChatGLM3-6B", "q35_9b": "Qwen3.5-9B (NF4)",
}
# only these tags are part of tonight's variance study (have or will get multi-samples)
STUDY_TAGS = ["q3_4b", "8b", "q34bt", "14b", "pol4", "r18b", "k2nf4", "3827"]
TASKS = ["aime24", "aime25"]


def parse_fname(fn):
    # r_<tag>_<task>_think[_s<k>].json  (tag may contain underscores)
    m = re.match(r"r_(.+?)_(aime2[45])_think(?:_s(\d+))?\.json$", fn)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3) or 1)


def nested3():
    return defaultdict(lambda: defaultdict(dict))


def load_samples():
    samples = nested3()  # tag -> task -> {sample_idx: {id: (ok, gen_len, err)}}
    accs = nested3()     # tag -> task -> {sample_idx: accuracy}
    for f in sorted(glob.glob(os.path.join(RES, "r_*_aime2*_think*.json"))):
        parsed = parse_fname(os.path.basename(f))
        if not parsed:
            continue
        tag, task, k = parsed
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue  # mid-write by the running queue
        rs = d.get("results") or []
        if not rs:
            continue
        per = {r["id"]: (bool(r.get("ok")), r.get("gen_len") or 0, r.get("err")) for r in rs}
        samples[tag][task][k] = per
        accs[tag][task][k] = d.get("accuracy")
    return samples, accs


def stats_for(per_item):
    """per_item: {id: [ok per sample]} -> avg@k, pass@k, n_items, k"""
    if not per_item:
        return None
    k = min(len(v) for v in per_item.values())
    # restrict to items covered by all k samples for exact avg@k
    full = {i: v for i, v in per_item.items() if len(v) >= k}
    if not full:
        return None
    avgk = sum(sum(v[:k]) / k for v in full.values()) / len(full)
    passk = sum(1 for v in full.values() if any(v[:k])) / len(full)
    return dict(n_items=len(full), k=k, avgk=avgk, passk=passk)


def main():
    samples, accs = load_samples()
    lines = []
    ap = lines.append
    ap("# 20261022 夜间方差研究：AIME 思考模式多采样汇总（自动生成，勿手改）")
    ap("")
    ap(f"> 生成时间：{datetime.now().strftime('%F %H:%M')}；样本文件来自 `~/bench/results/r_*_aime2*_think*.json`。")
    ap("> avg@k = 每题 k 次采样正确率平均；pass@k = 至少一次正确的题目比例；")
    ap("> 仅统计所有 k 个样本都覆盖的题目（老档 n=15/30 口径差自动对齐）。")
    ap("")
    pooled = {}
    for task in TASKS:
        ap(f"## {task}")
        ap("")
        ap("| 模型 | 样本数 | 覆盖题数 | 各次采样 acc | avg@k | pass@k | 极差(pp) |")
        ap("|---|---|---|---|---|---|---|")
        rows = []
        for tag in STUDY_TAGS + [t for t in samples if t not in STUDY_TAGS]:
            if task not in samples.get(tag, {}):
                continue
            ks = sorted(samples[tag][task].keys())
            # union of item ids across samples
            ids = set()
            for k in ks:
                ids |= set(samples[tag][task][k].keys())
            per_item = {i: [samples[tag][task][k][i][0] for k in ks if i in samples[tag][task][k]]
                        for i in sorted(ids)}
            st = stats_for(per_item)
            if st is None:
                continue
            acc_str = "/".join(f"{accs[tag][task].get(k, float('nan'))*100:.1f}" for k in ks)
            spread = (max(accs[tag][task][k] for k in ks) - min(accs[tag][task][k] for k in ks)) * 100
            rows.append((st["avgk"], f"| {NAMES.get(tag, tag)} | {st['k']} | {st['n_items']} | "
                        f"{acc_str} | **{st['avgk']*100:.1f}** | {st['passk']*100:.1f} | {spread:.1f} |"))
            pooled.setdefault(tag, {})[task] = {
                "samples": {str(k): {"acc": accs[tag][task][k],
                                     "items": {i: v[0] for i, v in samples[tag][task][k].items()},
                                     "gen_len": {i: v[1] for i, v in samples[tag][task][k].items()},
                                     "err": {i: v[2] for i, v in samples[tag][task][k].items()}}
                            for k in ks},
                "avgk": st["avgk"], "passk": st["passk"], "n_items": st["n_items"], "k": st["k"],
            }
        for _, row in sorted(rows, reverse=True):
            ap(row)
        ap("")
    ap("## 说明")
    ap("")
    ap("- tag 对照：q3_4b=Qwen3-4B、8b=Qwen3-8B-AWQ、q34bt=Thinking-2507、14b=Qwen3-14B-AWQ、")
    ap("  pol4=Polaris-4B、r18b=R1-0528-8B、k2nf4=K2-Horizon-7B、3827=Qwen3.8-27B；")
    ap("  其余为单采样参考行。")
    ap("- 本文件每小时由自动检查刷新（队列新样本落盘后重跑 `code/eval/analyze_night_var.py`）。")
    # ---- M2: variance calibration ----
    ap("")
    ap("## M2 方差校准（同模型单次采样波动，随样本增加自动更新）")
    ap("")
    ap("| 模型 | 任务 | k | 各次 acc | 极差(pp) | 标准差(pp) |")
    ap("|---|---|---|---|---|---|")
    ranges_all, ranges_k4 = [], []
    for tag in STUDY_TAGS:
        for task in TASKS:
            d = pooled.get(tag, {}).get(task)
            if not d or d.get("k", 0) < 2:
                continue
            accs_l = [v["acc"] * 100 for v in d["samples"].values()]
            rng = max(accs_l) - min(accs_l)
            mean = sum(accs_l) / len(accs_l)
            std = (sum((a - mean) ** 2 for a in accs_l) / len(accs_l)) ** 0.5
            ranges_all.append(rng)
            if d["k"] >= 4:
                ranges_k4.append(rng)
            ap(f"| {NAMES.get(tag, tag)} | {task} | {d['k']} | "
               + "/".join(f"{a:.1f}" for a in accs_l) + f" | {rng:.1f} | {std:.1f} |")
    ap("")
    if ranges_all:
        ranges_all.sort()
        med = ranges_all[len(ranges_all) // 2]
        k4txt = (f"；k=4 组合极差 {min(ranges_k4):.1f}~{max(ranges_k4):.1f} pp" if ranges_k4
                 else "")
        ap(f"**结论（自动）**：现有 {len(ranges_all)} 个 k≥2 模型×任务组合，单次采样极差中位数 "
           f"**{med:.1f} pp**{k4txt}。README 旧经验值 \"±7pp 内视为噪声\" 与实测同量级但偏保守，"
           f"单次 AIME 跑分差异在 ~{med:.0f} pp 以内不应下排名结论；模型间判定请以 avg@k + "
           "bootstrap CI 为准（见 20261022_significance.md）。")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(pooled, open(OUT_JSON, "w", encoding="utf-8"))
    print(f"wrote {OUT_MD}")
    print(f"models pooled: {len(pooled)}")


if __name__ == "__main__":
    main()
