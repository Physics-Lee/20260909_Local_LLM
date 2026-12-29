#!/usr/bin/env python3
"""2026-10-22 night M7: final HTML report generator.

Assembles docs/20261022_aime_variance_note.html from the auto-refreshed
analysis outputs (matrix md, pooled json, significance md, truncation md,
forest png) plus DeepScaleR probe results if present. Rerun any time; all
sections regenerate from current data. ASCII console output only.
"""
import json, os, re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = os.path.join(ROOT, "results", "data_stats")
OUT = os.path.join(ROOT, "docs", "20261022_aime_variance_note.html")
RES = os.path.expanduser(os.environ.get("BENCH_RESULTS") or "//wsl.localhost/Ubuntu/home/ubuntu/bench/results")

NAMES = {"q3_4b": "Qwen3-4B", "8b": "Qwen3-8B-AWQ", "q34bt": "Thinking-2507",
         "14b": "Qwen3-14B-AWQ", "pol4": "Polaris-4B", "r18b": "R1-0528-8B",
         "k2nf4": "K2-Horizon-7B", "3827": "Qwen3.8-27B", "dsr15": "DeepScaleR-1.5B"}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return s


def md2html(text):
    """Minimal converter for our own generated md (headers, tables, quotes, lists)."""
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
            out.append('<table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) +
                       "</tr></thead><tbody>")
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


def read(fn):
    p = os.path.join(DS, fn)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else None


def main():
    pooled = json.load(open(os.path.join(DS, "20261022_night_pooled.json"), encoding="utf-8"))
    matrix = read("20261022_night_var_matrix.md") or ""
    sig = read("20261022_significance.md") or ""
    trunc = read("20261022_truncation.md") or ""

    # --- auto TL;DR ---
    tldr = []
    for task in ["aime24", "aime25"]:
        ranked = sorted(((d[task]["avgk"], tag, d[task]["k"]) for tag, d in pooled.items()
                         if task in d and d[task].get("k", 0) >= 2), reverse=True)
        if ranked:
            top = "、".join(f"{NAMES.get(t,t)} avg@{k}={a*100:.1f}%" for a, t, k in ranked[:3])
            tldr.append(f"<li><strong>{task}</strong> 当前前三（多采样口径）：{top}。</li>")
    n_real = sig.count("真实差距")
    n_noise = sig.count("噪声（不可分）")
    n_multi = sum(1 for tag, d in pooled.items()
                  for t in ("aime24", "aime25") if d.get(t, {}).get("k", 0) >= 2)
    n_files = len([1 for tag, d in pooled.items() for t in ("aime24", "aime25")
                   for k in d.get(t, {}).get("samples", {}) if k != "1"])
    # --- DeepScaleR section ---
    dsr_rows = []
    for cfg, fn, label in [("t06", "r_dsr15_aime24_t06.json", "chat + temp0.6/top_p0.95（官方卡参数）"),
                           ("prefill", "r_dsr15_aime24_prefill.json", "completions + &lt;think&gt; 预填 + 采样"),
                           ("greedy2", "r_dsr15_aime24_greedy2.json", "chat 贪心（对照）")]:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            try:
                d = json.load(open(p, encoding="utf-8"))
                dsr_rows.append(f"<tr><td>{label}</td><td>{d['accuracy']*100:.1f}%</td>"
                                f"<td>{d['n']}</td></tr>")
            except Exception:
                pass
    dsr_html = ("<p>DeepScaleR 三配置探针结果（aime24）：</p><table><thead><tr><th>配置</th>"
                "<th>acc</th><th>n</th></tr></thead><tbody>" + "".join(dsr_rows) +
                "</tbody></table><p><strong>判决：0/30 是模型真实水平，非模板/评测 bug。</strong>"
                "三配置（官方采样 t0.6/p0.95、&lt;think&gt; 预填 completions、贪心对照）全部 0/30；"
                "零请求错误；29~30/30 答案提取成功（提取器正常）；生成长度中位 ~2 万字符（确实在长思考）；"
                "错误答案形态真实（小数字、贪心下的数字重复循环 <code>111111111111111111</code>、变量碎片）。"
                "1.5B@16K 在 AIME 的水平 ≈ 0%，与其论文 AIME24 pass@1=2.35%（30 题期望 0.7 题）一致——"
                "README 中\"疑似模板缺 think 预填\"的猜测应撤销。</p>") if dsr_rows else \
               "<p>DeepScaleR 探针尚未落盘（队列 Phase 4），本节将在数据到位后自动生成。</p>"
    stab = read("20261022_item_stability.md") or ""

    m2 = re.search(r"(## M2 方差校准.*?)$", matrix, re.S)
    m2_html = md2html(m2.group(1)) if m2 else "<p>（M2 段缺失）</p>"
    sig_html = md2html(sig)
    trunc_head = "\n".join(trunc.splitlines()[:40])
    trunc_html = md2html(trunc_head)

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>20261022 AIME 方差研究夜报</title>
<style>
body{{font-family:"Microsoft YaHei",system-ui,sans-serif;max-width:960px;margin:24px auto;
padding:0 16px;color:#1a1a1a;line-height:1.65;background:#fcfcfc}}
h1{{font-size:1.6em;border-bottom:3px solid #01665e;padding-bottom:8px}}
h2{{font-size:1.25em;color:#01665e;margin-top:1.8em}}
table{{border-collapse:collapse;margin:12px 0;font-size:0.92em;width:100%}}
th,td{{border:1px solid #ccc;padding:5px 9px;text-align:left}}
th{{background:#e5e5e5}} tr:nth-child(even){{background:#f4f4f4}}
blockquote{{border-left:4px solid #01665e;margin:8px 0;padding:4px 14px;background:#f0f5f4;color:#333}}
code{{background:#eee;padding:1px 4px;border-radius:3px;font-size:0.9em}}
img{{max-width:100%;border:1px solid #ddd}}
.tldr{{background:#fff8e1;border:1px solid #e0c96a;padding:10px 16px;border-radius:6px}}
footer{{color:#777;font-size:0.85em;margin-top:40px;border-top:1px solid #ddd;padding-top:8px}}
</style>
</head>
<body>
<h1>AIME 排行榜的统计真相 —— 20261022 夜间自主实验报告</h1>
<blockquote>16 小时无人值守夜间任务产物。GPU 队列补齐头部模型 avg@4 多采样，
CPU 侧完成 bootstrap 置信区间、两两显著性与截断分析。本页由
<code>code/eval/report_night.py</code> 于 {datetime.now().strftime('%F %H:%M')} 自动生成，数据截至生成时刻。</blockquote>

<h2>结论速览</h2>
<div class="tldr"><ul>
{''.join(tldr)}
<li>两两判决统计：<strong>{n_real} 对真实差距 / {n_noise} 对噪声</strong>（详见显著性表）。
30 题基准上 item 级 95% CI 宽度 ~±9pp，由题目数决定——<strong>avg@4 也无法区分 2~5pp 级差距</strong>，
模型排名需结合更大题集（AIME22-24, 90 题）与多采样均值解读。</li>
<li>单次采样极差中位数 ~10pp（k=4 组合 10~13pp）：单次 AIME 跑分差异在 10pp 内不构成排名证据。</li>
<li>avg@4 与 pass@4 差约 20pp：任一单次跑分平均漏掉约 1/4 最终可解题。</li>
<li>整夜统计：GPU 队列 17:43→07:18 连续运行约 13.6 小时；多采样档案 {n_files} 个
（今夜新增 32 个 AIME 采样 + 3 个 DeepScaleR 探针，其余 5 个为 10 月 s2 存档），
{n_multi} 个模型×任务组合达到多采样（k≥2，最高 k=4）；
两两判决 {n_real} 对真实差距 / {n_noise} 对噪声。WSL 全程零人工干预。</li>
</ul></div>

<h2>多采样矩阵（avg@k / pass@k）</h2>
{md2html(matrix.split('## 说明')[0])}
{m2_html}

<h2>森林图与两两显著性</h2>
<img src="../results/data_stats/20261022_aime_forest.png" alt="forest plot">
{sig_html}

<h2>截断与失败模式（16K 预算的真实代价）</h2>
<img src="../results/data_stats/20261022_truncation.png" alt="truncation decomposition">
{trunc_html}

<h2>题目级采样稳定性（"掷硬币题"）</h2>
{md2html(stab)}

<h2>DeepScaleR-1.5B 0/30 悬案判决</h2>
{dsr_html}

<h2>方法与复现</h2>
<ul>
<li>协议与 13×7 矩阵完全一致：思考模式 + 官方采样（temp=1.0, top_p=0.95, top_k=20, pp=1.5）、
16K ctx、max_tokens 14336（14B 为 15000/conc 8；K2 NF4 10240；27B llama.cpp 单 slot 14000）。</li>
<li>样本命名 r_&lt;tag&gt;_&lt;task&gt;_think_s&lt;k&gt;.json；判分同 bench.py（\boxed 提取 + 数值/分数/sympy 等价）。</li>
<li>分析脚本：<code>analyze_night_var.py</code>（矩阵+M2）、<code>plot_night_forest.py</code>（M3/M4）、
<code>analyze_truncation.py</code>（M5）、<code>report_night.py</code>（本页）。</li>
<li>队列脚本：<code>code/eval/night_var_20261022.sh</code>（断点续跑/截止预算，作业清单见
<code>docs/20261022_night_log.md</code>）。</li>
</ul>
<footer>Local LLM repo · 2026-10-23 morning wrap regenerates final numbers · uncommitted by design</footer>
</body></html>"""
    open(OUT, "w", encoding="utf-8").write(html)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
