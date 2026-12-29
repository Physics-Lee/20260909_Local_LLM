#!/usr/bin/env python3
"""20261023 night2 analysis: factuality/knowledge matrix from r_*_{sqaen,csqa,mmlu}.json.
Outputs: results/data_stats/20261023_facts_matrix.md (+ machine json).
Metrics: strict/loose accuracy, attempted rate (proxy: non-empty pred and not a refusal),
plus per-topic breakdown for SimpleQA tasks. ASCII console only."""
import glob, json, os, re
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")
OUT_MD = os.path.join(ROOT, "results", "data_stats", "20261023_facts_matrix.md")
OUT_JSON = os.path.join(ROOT, "results", "data_stats", "20261023_facts_pooled.json")

NAMES = {"q354b": "Qwen3.5-4B", "q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ",
         "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "q34bt": "Thinking-2507",
         "r18b": "R1-0528-8B", "gptoss": "gpt-oss-20b", "orn9b": "Ornith-1.5-9B",
         "3827": "Qwen3.8-27B"}
BENCH = [("sqaen", "SimpleQA-EN"), ("csqa", "Chinese-SimpleQA"), ("mmlu", "MMLU-Pro1000"),
         ("sqaen_full", "SimpleQA-EN(full)"), ("csqa_full", "Chinese-SQ(full)")]
REFUSAL = ("i don't know", "unknown", "无法", "不知道", "不确定", "i'm not sure", "not sure", "无法确定")

def main():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "r_*.json"))):
        fn = os.path.basename(f)
        m = re.match(r"r_(.+?)_(sqaen|csqa|mmlu|mmlucloze)(?:_full)?\.json$", fn)
        if not m:
            continue
        tag, bench = m.group(1), m.group(2)
        full = fn.endswith("_full.json")
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        rs = d.get("results") or []
        if not rs or d.get("err_rate", 1) > 0.5:
            continue  # instant-error garbage from the machine's death throes
        n = len(rs)
        att = sum(1 for r in rs if r.get("pred") and not any(x in str(r["pred"]).lower()[:60] for x in REFUSAL))
        rows.setdefault(tag, {})[bench + ("_full" if full else "")] = {
            "n": n, "strict": d.get("accuracy_strict", 0), "loose": d.get("accuracy_loose", 0),
            "err": d.get("err_rate", 0), "attempted": att / n, "sec": d.get("total_sec", 0),
            "mtime": os.path.getmtime(f),
            "items": {r["id"]: (bool(r.get("ok_strict")), bool(r.get("ok_loose")), str(r.get("pred"))[:120]) for r in rs},
        }
    # files re-graded tonight (2026-10-26 20:00+) with the robust letter extractor
    REDONE_TS = datetime(2026, 10, 26, 20, 0).timestamp()
    def dagger(tag):
        return "†" if "mmlu" in rows.get(tag, {}) and rows[tag]["mmlu"]["mtime"] > REDONE_TS else ""
    md = ["# 20261023 知识/事实性基准矩阵（自动生成，勿手改）", "",
          f"> 生成时间 {datetime.now().strftime('%F %H:%M')}；来源 ~/bench/results/r_*_{{sqaen,csqa,mmlu}}*.json。",
          "> strict=归一化精确匹配（MMLU 为字母）；loose=金标包含于回答（仅 SimpleQA 类有意义）；",
          "> 尝试率=非空且回答非拒答比例（SimpleQA 口径里的 attempted，低尝试率=爱说不知道）.", ""]
    for key, label in BENCH:
        have = [(v[key]["strict"], t) for t, v in rows.items() if key in v]
        if not have:
            continue
        md.append(f"## {label}")
        md.append("")
        md.append("| 模型 | n | strict | loose | 尝试率 | err |")
        md.append("|---|---|---|---|---|---|")
        any_dagger = False
        for s, t in sorted(have, reverse=True):
            v = rows[t][key]
            md_ = dagger(t) if key == "mmlu" else ""
            any_dagger = any_dagger or bool(md_)
            md.append(f"| {NAMES.get(t, t)}{md_} | {v['n']} | **{v['strict']*100:.1f}%** | "
                      f"{v['loose']*100:.1f}% | {v['attempted']*100:.0f}% | {v['err']*100:.1f}% |")
        md.append("")
        if any_dagger:
            md.append("> † = 2026-10-26 晚用修复版字母提取（bench_facts2：剥 <think>/标记词/末字母）重测；"
                      "原版取首字母被思考文本污染（≈随机 10% 瞎猜基线）。")
            md.append("")
    # recognition vs recall: MCQ (mmlu) vs cloze (mmlucloze) on the SAME questions
    pairs = [(t, v) for t, v in rows.items() if "mmlu" in v and "mmlucloze" in v]
    if pairs:
        md.append("## 再认 vs 回忆（同题双模式：选择题 vs 填空，幻觉倾向量化）")
        md.append("")
        md.append("| 模型 | 选择题 strict | 填空 strict | 填空 loose | 再认-回忆差(以loose计) |")
        md.append("|---|---|---|---|---|")
        for t, v in sorted(pairs, key=lambda kv: -kv[1]["mmlu"]["strict"]):
            mcq = v["mmlu"]["strict"]
            cz_s, cz_l = v["mmlucloze"]["strict"], v["mmlucloze"]["loose"]
            md.append(f"| {NAMES.get(t, t)} | {mcq*100:.1f}% | {cz_s*100:.1f}% | "
                      f"{cz_l*100:.1f}% | **{(mcq-cz_l)*100:+.1f}pp** |")
        md.append("")
        md.append("- 差值大 = 认得出但写不出/爱编（生成端幻觉倾向）；差值小 = 知识 retrieval 一致。")
        md.append("- 注意：填空判分比选择题严格（选项文本精确/包含匹配 vs 单字母），差值天然偏正，")
        md.append("  模型间相对比较比绝对值更有意义。")
        md.append("")
    # topic breakdown for csqa (Chinese knowledge hot spots)
    try:
        task_lines = open(os.path.join(os.path.dirname(RES), "tasks", "csqa1200.jsonl"), encoding="utf-8").read().splitlines()
        topics = {json.loads(l)["id"]: json.loads(l)["topic"] for l in task_lines}
        agg = defaultdict(lambda: [0, 0])
        for tag in rows:
            if "csqa" not in rows[tag]:
                continue
            for iid, (ok, _, _) in rows[tag]["csqa"]["items"].items():
                t = topics.get(iid, "?")
                agg[t][0] += ok
                agg[t][1] += 1
        if agg:
            md.append("## Chinese-SimpleQA 分主题 strict（全模型合计，找集体短板）")
            md.append("")
            md.append("| 主题 | 平均strict | 题次 |")
            md.append("|---|---|---|")
            for t, (c, n) in sorted(agg.items(), key=lambda kv: kv[1][0] / kv[1][1]):
                md.append(f"| {t} | {c/n*100:.0f}% | {n} |")
            md.append("")
    except Exception as e:
        md.append(f"(topic breakdown skipped: {e})")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(rows, open(OUT_JSON, "w", encoding="utf-8"))
    print("wrote", OUT_MD)
    print("tags:", len(rows))


if __name__ == "__main__":
    main()
