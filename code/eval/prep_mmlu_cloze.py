#!/usr/bin/env python3
"""Prep MMLU-Pro cloze (fill-in-the-blank) variant: SAME 1000 questions as
mmlupro1000.jsonl but no options shown; gold = text of the correct option.
Enables recognition(MCQ) vs recall(cloze) comparison per model.
Run inside WSL vllm env. ASCII console only."""
import json, os
import pandas as pd

B = os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench")
RAW = f"{B}/data_raw/mmlupro.parquet"
SRC = f"{B}/tasks/mmlupro1000.jsonl"
OUT = f"{B}/tasks/mmlu_cloze1000.jsonl"

PROMPT = ("Answer the following question with just the short final answer "
          "(no options, no explanation).\n\nQuestion: {q}\nAnswer:")

df = pd.read_parquet(RAW)
by_qid = {str(r["question_id"]): r for _, r in df.iterrows()}
n = 0
with open(OUT, "w", encoding="utf-8") as f:
    for line in open(SRC, encoding="utf-8"):
        it = json.loads(line)
        qid = it["id"].replace("mmlu-", "")
        r = by_qid.get(qid)
        if r is None:
            continue
        gold_text = str(r["options"][int(r["answer_index"])])
        f.write(json.dumps({
            "id": it["id"], "prompt": PROMPT.format(q=r["question"]),
            "answer": gold_text, "topic": r["category"],
            "gold_letter": it["answer"], "gold_text": gold_text,
        }, ensure_ascii=False) + "\n")
        n += 1
print("wrote", n, "cloze items")
