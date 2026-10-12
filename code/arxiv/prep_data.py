import json, os, random
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset

PROMPT = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{{}} 中。\n\n{q}"

def dump(name, rows):
    with open(f"/home/ubuntu/bench/tasks/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))

os.makedirs("/home/ubuntu/bench/tasks", exist_ok=True)

gsm = load_dataset("openai/gsm8k", "main", split="test")
random.Random(42).shuffle(list.__self__) if False else None
idx = list(range(len(gsm))); random.Random(42).shuffle(idx)
rows = []
for i in idx[:300]:
    ex = gsm[i]
    gold = ex["answer"].split("####")[-1].strip().replace(",", "")
    rows.append({"id": f"gsm8k-{i}", "prompt": PROMPT.format(q=ex["question"]), "answer": gold})
dump("gsm8k300", rows)

m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
idx = list(range(len(m500))); random.Random(42).shuffle(idx)
rows = []
for i in idx[:250]:
    ex = m500[i]
    rows.append({"id": f"math500-{i}", "prompt": PROMPT.format(q=ex["problem"]), "answer": str(ex["answer"])})
dump("math250", rows)

aime = load_dataset("HuggingFaceH4/aime_2024", split="train")
rows = [{"id": f"aime24-{i}", "prompt": PROMPT.format(q=ex["problem"]), "answer": str(ex["answer"])} for i, ex in enumerate(aime)]
dump("aime24", rows)

for repo, split in [("yentinglin/aime_2025", "train"), ("MathArena/aime_2025", "train"), ("opencompass/AIME2025", "test")]:
    try:
        a25 = load_dataset(repo, split=split)
        fcol = "problem" if "problem" in a25.column_names else "question"
        acol = "answer" if "answer" in a25.column_names else "solution"
        rows = [{"id": f"aime25-{i}", "prompt": PROMPT.format(q=ex[fcol]), "answer": str(ex[acol])} for i, ex in enumerate(a25)]
        dump("aime25", rows)
        break
    except Exception as e:
        print("skip", repo, str(e)[:100])
