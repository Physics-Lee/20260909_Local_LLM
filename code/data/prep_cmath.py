import json, os, random

PROMPT = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{{}} 中。\n\n{q}"
B = os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench")
rows = []
with open(f"{B}/raw/cmath/cmath_test.jsonl", encoding="utf-8") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        rows.append({"id": f"cmath-g{d['grade']}-{i}", "prompt": PROMPT.format(q=d["question"]),
                     "answer": str(d["golden"]), "grade": d["grade"]})
idx = list(range(len(rows))); random.Random(42).shuffle(idx)
sel = rows[:300]  # stratified-ish: just take first 300 of shuffle
with open(f"{B}/tasks/cmath300.jsonl", "w", encoding="utf-8") as f:
    for r in sel:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print("cmath300 by grade:", dict(sorted(Counter(r["grade"] for r in sel).items())))
