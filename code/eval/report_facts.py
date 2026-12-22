#!/usr/bin/env python3
"""20261023 night2 final report generator: docs/20261023_facts_note.html.
Reads 20261023_facts_matrix.md + pooled json, auto-assembles. Rerun anytime."""
import json, os, re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = os.path.join(ROOT, "results", "data_stats")
OUT = os.path.join(ROOT, "docs", "20261023_facts_note.html")

NAMES = {"q354b": "Qwen3.5-4B", "q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ",
         "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "q34bt": "Thinking-2507",
         "r18b": "R1-0528-8B", "gptoss": "gpt-oss-20b", "orn9b": "Ornith-1.5-9B",
         "3827": "Qwen3.8-27B"}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return s


def md2html(text):
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not set("".join(cells)) <= set("-: "):
                    rows.append(cells)
                i += 1
            out.append('<table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>")
            for r in rows[1:]:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            continue
        if l.startswith("#"):
            n = len(l) - len(l.lstrip("#"))
            out.append(f"<h{n}>{inline(l.lstrip('# ').strip())}</h{n}>")
        elif l.startswith(">"):
            out.append(f"<blockquote>{inline(l.lstrip('> ').strip())}</blockquote>")
        elif l.startswith("- "):
            out.append(f"<li>{inline(l[2:].strip())}</li>")
        elif l.strip():
            out.append(f"<p>{inline(l.strip())}</p>")
        i += 1
    return "\n".join(out)


def main():
    pooled = json.load(open(os.path.join(DS, "20261023_facts_pooled.json"), encoding="utf-8"))
    matrix = open(os.path.join(DS, "20261023_facts_matrix.md"), encoding="utf-8").read()
    # auto TL;DR leaders
    lead = []
    for key, label in [("sqaen", "SimpleQA-EN"), ("csqa", "Chinese-SimpleQA"), ("mmlu", "MMLU-Pro")]:
        have = sorted(((v[key]["strict"], t) for t, v in pooled.items() if key in v), reverse=True)
        if have:
            top = "、".join(f"{NAMES.get(t,t)} {s*100:.1f}%" for s, t in have[:3])
            lead.append(f"<li><strong>{label}</strong> 前三：{top}。</li>")
    n_models = len(pooled)
    # hallucination-profile extremes
    def has(t, *ks):
        return t in pooled and all(k in pooled[t] for k in ks)
    zh_en = [(pooled[t]["csqa"]["strict"] - pooled[t]["sqaen"]["strict"], t)
             for t in pooled if has(t, "csqa", "sqaen")]
    if zh_en:
        d, t = max(zh_en, key=lambda x: x[0])
        lead.append(f"<li><strong>语言偏科之最</strong>：{NAMES.get(t,t)} 中文 strict {pooled[t]['csqa']['strict']*100:.1f}% vs 英文 {pooled[t]['sqaen']['strict']*100:.1f}%（差 {d*100:+.1f}pp）。</li>")
    vb = [((pooled[t]["csqa"]["loose"] - pooled[t]["csqa"]["strict"]), t)
          for t in pooled if has(t, "csqa")]
    if vb:
        d, t = max(vb, key=lambda x: x[0])
        lead.append(f"<li><strong>啰嗦惩罚之最</strong>：{NAMES.get(t,t)} 中文 strict→loose 提升 {d*100:+.1f}pp（{pooled[t]['csqa']['strict']*100:.1f}%→{pooled[t]['csqa']['loose']*100:.1f}%，知识在、格式错）。</li>")
    rc = [((pooled[t]["mmlu"]["strict"] - pooled[t]["mmlucloze"]["loose"]), t)
          for t in pooled if has(t, "mmlu", "mmlucloze")]
    if rc:
        d, t = max(rc, key=lambda x: x[0])
        lead.append(f"<li><strong>再认-回忆差之最</strong>：{NAMES.get(t,t)} 选择题 {pooled[t]['mmlu']['strict']*100:.1f}% vs 填空 loose {pooled[t]['mmlucloze']['loose']*100:.1f}%（{d*100:+.1f}pp，认得出写不出）。</li>")
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>20261023 知识/事实性基准夜报</title>
<style>
body{{font-family:"Microsoft YaHei",system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1a1a1a;line-height:1.65;background:#fcfcfc}}
h1{{font-size:1.6em;border-bottom:3px solid #8c510a;padding-bottom:8px}}
h2{{font-size:1.25em;color:#8c510a;margin-top:1.8em}}
table{{border-collapse:collapse;margin:12px 0;font-size:0.92em;width:100%}}
th,td{{border:1px solid #ccc;padding:5px 9px;text-align:left}}
th{{background:#e8e0d0}} tr:nth-child(even){{background:#f6f3ec}}
blockquote{{border-left:4px solid #8c510a;margin:8px 0;padding:4px 14px;background:#f7f2e7;color:#333}}
code{{background:#eee;padding:1px 4px;border-radius:3px}}
.tldr{{background:#fff8e1;border:1px solid #e0c96a;padding:10px 16px;border-radius:6px}}
footer{{color:#777;font-size:0.85em;margin-top:40px;border-top:1px solid #ddd;padding-top:8px}}
</style></head><body>
<h1>本地舰队的知识底色 —— SimpleQA / 中文-SimpleQA / MMLU-Pro 报告</h1>
<blockquote>64 小时自主任务（16+24+24）产物。13 模型数学矩阵之外的第三个维度：事实性记忆与知识广度。
范围：SimpleQA-EN / 中文-SimpleQA / MMLU-Pro 选择题 + MMLU 填空版（再认 vs 回忆）。
gpt-oss-20b（16GB 判定装不下，证据 eng2_gptoss_a1/a2.log）与 Ornith-1.5-9B（需新 llama.cpp）本轮封存。
本页由 <code>code/eval/report_facts.py</code> 于 {datetime.now().strftime('%F %H:%M')} 自动生成。</blockquote>
<h2>结论速览</h2>
<div class="tldr"><ul>
{''.join(lead)}
<li>覆盖 {n_models} 个模型 × 3 基准（子采样口径，旗舰另跑全量）。</li>
<li>与数学维度的交叉解读见各表；注意 strict/loose 差 = 表述不精确，尝试率低 = 爱答"不知道"（保守幻觉策略）。</li>
</ul></div>
{md2html(matrix)}
<h2>方法与复现</h2>
<ul>
<li>子采样：SimpleQA-EN 1500/4321（按主题分层）、中文-SimpleQA 1200/3000（按大类分层）、MMLU-Pro 1000/12032（按学科分层），seed=42（<code>code/eval/prep_facts.py</code>）。</li>
<li>协议：贪心解码（思考专精模型 t0.6/p0.95）、max_tokens 640（MCQ 2048）、判分 <code>code/eval/bench_facts.py</code>（EN/ZH 归一化 + 金标包含；MMLU 字母提取）。</li>
<li>结果文件 r_&lt;tag&gt;_{{sqaen,csqa,mmlu}}.json；新模型路径 ~/models/gpt-oss-20b、~/models/ornith-1.5-9b。</li>
</ul>
<footer>Local LLM repo · nightly auto-regenerated · uncommitted by design</footer>
</body></html>"""
    open(OUT, "w", encoding="utf-8").write(html)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
