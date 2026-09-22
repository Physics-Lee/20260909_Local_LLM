import json, random
import pandas as pd

PROMPT = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{{}} 中。\n\n{q}"
B = "/home/ubuntu/bench"

def dump(name, rows):
    with open(f"{B}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "e.g. gold:", rows[0]["answer"])

gsm = pd.read_parquet(f"{B}/gsm8k.parquet")
idx = list(range(len(gsm))); random.Random(42).shuffle(idx)
rows = [{"id": f"gsm-{i}", "prompt": PROMPT.format(q=gsm.iloc[i]["question"]),
         "answer": str(gsm.iloc[i]["answer"]).split("####")[-1].strip().replace(",", "")} for i in idx[:300]]
dump("gsm8k300", rows)

m500 = [json.loads(l) for l in open(f"{B}/math500.jsonl", encoding="utf-8")]
idx = list(range(len(m500))); random.Random(42).shuffle(idx)
rows = [{"id": f"math-{i}", "prompt": PROMPT.format(q=m500[i]["problem"]),
         "answer": str(m500[i]["answer"])} for i in idx[:250]]
dump("math250", rows)

a24 = pd.read_parquet(f"{B}/aime24.parquet")
print("aime24 cols:", list(a24.columns))
rows = [{"id": f"aime24-{i}", "prompt": PROMPT.format(q=r["problem"]), "answer": str(r["answer"])} for i, r in a24.iterrows()]
dump("aime24", rows)

a25 = pd.read_parquet(f"{B}/aime25.parquet")
print("aime25 cols:", list(a25.columns))
rows = [{"id": f"aime25-{i}", "prompt": PROMPT.format(q=r["problem"]), "answer": str(r["answer"])} for i, r in a25.iterrows()]
dump("aime25", rows)
