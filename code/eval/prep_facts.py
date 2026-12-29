#!/usr/bin/env python3
"""Prep factuality/knowledge task files from downloaded raw datasets.
Run INSIDE WSL vllm env: python prep_facts.py
Outputs to ~/bench/tasks/: sqa_en.jsonl (full), sqa_en1500.jsonl, csqa.jsonl (full),
csqa1200.jsonl, mmlupro1000.jsonl. Stratified subsampling seed=42.
ASCII console output only."""
import json, os, random
from collections import defaultdict
import pandas as pd

B = os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench")
RAW = f"{B}/data_raw"
OUT = f"{B}/tasks"

PROMPT_EN = ("Answer the following question with just the short final answer "
             "(a name, number, or date). Do not explain.\n\nQuestion: {q}\nAnswer:")
PROMPT_ZH = ("请直接用最简短的最终答案回答下面的问题（名称/数字/日期），不要任何解释。\n\n问题：{q}\n答：")
PROMPT_MCQ = ("The following is a multiple choice question. Answer with ONLY the letter "
              "of the correct option.\n\n{q}\n{opts}\nAnswer:")

def write(name, rows):
    with open(f"{OUT}/{name}", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {name}: {len(rows)}")

def stratified(rows, key, n, seed=42):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out = []
    keys = sorted(by)
    while len(out) < n and any(by[k] for k in keys):
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    rng.shuffle(out)
    return out

def main():
    # English SimpleQA
    df = pd.read_parquet(f"{RAW}/simpleqa_en.parquet")
    full = [{"id": f"sqa-{i}", "prompt": PROMPT_EN.format(q=r["problem"]),
             "answer": str(r["answer"]), "topic": r["metadata"]["topic"],
             "answer_type": r["metadata"]["answer_type"]}
            for i, r in df.iterrows()]
    write("sqa_en.jsonl", full)
    write("sqa_en1500.jsonl", stratified(full, "topic", 1500))

    # Chinese SimpleQA
    lines = [json.loads(l) for l in open(f"{RAW}/csimpleqa.jsonl", encoding="utf-8")]
    czh = [{"id": f"csqa-{l['id'][:8]}", "prompt": PROMPT_ZH.format(q=l["question"]),
            "answer": str(l["answer"]), "topic": l["primary_category"]}
           for l in lines]
    write("csqa.jsonl", czh)
    write("csqa1200.jsonl", stratified(czh, "topic", 1200))

    # MMLU-Pro
    df2 = pd.read_parquet(f"{RAW}/mmlupro.parquet")
    mcq = []
    for _, r in df2.iterrows():
        letters = [chr(65 + i) for i in range(len(r["options"]))]
        opts = "\n".join(f"{L}. {o}" for L, o in zip(letters, r["options"]))
        mcq.append({"id": f"mmlu-{r['question_id']}",
                    "prompt": PROMPT_MCQ.format(q=r["question"], opts=opts),
                    "answer": letters[int(r["answer_index"])], "topic": r["category"]})
    write("mmlupro1000.jsonl", stratified(mcq, "topic", 1000))
    print("done")

if __name__ == "__main__":
    main()
