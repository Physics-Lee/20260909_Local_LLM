import json, os, random
import pandas as pd

PROMPT = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{{}} 中。\n\n{q}"
B = os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench")

def dump(name, rows):
    with open(f"{B}/tasks/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "e.g. gold:", rows[0]["answer"])

gsm = pd.read_parquet(f"{B}/raw/gsm8k.parquet")
idx = list(range(len(gsm))); random.Random(42).shuffle(idx)
rows = [{"id": f"gsm-{i}", "prompt": PROMPT.format(q=gsm.iloc[i]["question"]),
         "answer": str(gsm.iloc[i]["answer"]).split("####")[-1].strip().replace(",", "")} for i in idx[:300]]
dump("gsm8k300", rows)

m500 = [json.loads(l) for l in open(f"{B}/raw/math500.jsonl", encoding="utf-8")]
idx = list(range(len(m500))); random.Random(42).shuffle(idx)
rows = [{"id": f"math-{i}", "prompt": PROMPT.format(q=m500[i]["problem"]),
         "answer": str(m500[i]["answer"])} for i in idx[:250]]
dump("math250", rows)

a24 = pd.read_parquet(f"{B}/raw/aime24.parquet")
print("aime24 cols:", list(a24.columns))
rows = [{"id": f"aime24-{i}", "prompt": PROMPT.format(q=r["problem"]), "answer": str(r["answer"])} for i, r in a24.iterrows()]
dump("aime24", rows)

# AIME 2022/2023/2024 complete (raw aime22_24.parquet, 90 items). Source rows are
# string-sorted (P1, P10..P15, P2..P9), so sort by real exam/problem number and
# encode both in the id.
import re
aimo = pd.read_parquet(f"{B}/raw/aime22_24.parquet")
def akey(url):
    m = re.search(r"(\d{4})_AIME_(I{1,2})_Problems/Problem_(\d+)", url)
    return (m.group(1), m.group(2), int(m.group(3)))
rows = []
for r in sorted(aimo.to_dict("records"), key=lambda r: akey(r["url"])):
    y, ex, n = akey(r["url"])
    rows.append({"id": f"aime{y[2:]}-{ex}-{n}", "prompt": PROMPT.format(q=r["problem"]),
                 "answer": str(r["answer"])})
dump("aime22_24", rows)
# per-year splits; 2024 deliberately not re-dumped under the name "aime24" —
# that task file is the HuggingFaceH4 version (ids aime24-0..29) and must stay comparable
for y in ("22", "23"):
    dump(f"aime{y}", [r for r in rows if r["id"].startswith(f"aime{y}-")])

a25 = pd.read_parquet(f"{B}/raw/aime25.parquet")
print("aime25 cols:", list(a25.columns))
rows = [{"id": f"aime25-{i}", "prompt": PROMPT.format(q=r["problem"]), "answer": str(r["answer"])} for i, r in a25.iterrows()]
dump("aime25", rows)

amc = pd.read_parquet(f"{B}/raw/amc.parquet")
rows = [{"id": f"amc-{int(r['id'])}", "prompt": PROMPT.format(q=r["problem"]),
         "answer": str(int(r["answer"]))} for _, r in amc.iterrows()]
dump("amc83", rows)

hist = pd.read_csv(f"{B}/raw/aime83_24.csv")
hist = hist[hist["Year"] < 2024]  # 2024 items already covered by aime24
hist = hist[~hist["Answer"].astype(str).str.contains("accepted")]  # drop 2022-II-8 dual-answer item
rows = [{"id": f"aime83_24-{r['ID']}", "prompt": PROMPT.format(q=r["Question"]),
         "answer": str(r["Answer"])} for _, r in hist.iterrows()]
dump("aime83_24", rows)
idx = list(range(len(rows))); random.Random(42).shuffle(idx)
dump("aime83_24_250", [rows[i] for i in idx[:250]])

a26 = pd.read_parquet(f"{B}/raw/aime26.parquet")
rows = [{"id": f"aime26-{int(r['problem_idx'])}", "prompt": PROMPT.format(q=r["problem"]),
         "answer": str(r["answer"])} for _, r in a26.iterrows()]
dump("aime26", rows)

# Omni-MATH (olympiad tier; 9 of 4428 items have no answer and are dropped)
omni = [r for r in (json.loads(l) for l in open(f"{B}/raw/omni.jsonl", encoding="utf-8")) if r["answer"]]
rows = [{"id": f"omni-{i}", "prompt": PROMPT.format(q=r["problem"]), "answer": r["answer"]} for i, r in enumerate(omni)]
dump("omni", rows)
idx = list(range(len(rows))); random.Random(42).shuffle(idx)
dump("omni250", [rows[i] for i in idx[:250]])

# OlympiadBench text-only open-ended maths; gold is often a LaTeX expression/interval.
# Task name "olymp" = English subset (OE_TO_maths_en_COMP); zh subsets keep their names.
def olymp(fname, name):
    df = pd.read_parquet(f"{B}/raw/{fname}.parquet")
    rows = [{"id": f"{name}-{r['id']}", "prompt": PROMPT.format(q=str(r["question"])),
             "answer": ", ".join(str(a).strip().strip("$") for a in r["final_answer"])} for _, r in df.iterrows()]
    dump(name, rows)
    if len(rows) > 500:  # sample for affordable runs, same convention as aime83_24_250
        idx = list(range(len(rows))); random.Random(42).shuffle(idx)
        dump(name + "250", [rows[i] for i in idx[:250]])
olymp("olymp_en", "olymp"); olymp("olymp_zh_comp", "olymp_zh_comp"); olymp("olymp_zh_cee", "olymp_zh_cee")

# AGIEval gaokao maths: multiple choice; 7 multi-select items get letter-string answers like "AD"
MC_PROMPT = "请解决以下数学选择题，一步步推理，并把最终选择的选项字母放在 \\boxed{{}} 中。\n\n{q}"
gk = pd.read_parquet(f"{B}/raw/gaokao.parquet")
rows = [{"id": f"gaokao-{i}", "prompt": MC_PROMPT.format(q=r["query"]),
         "answer": "".join("ABCD"[int(i)] for i in r["gold"])} for i, r in gk.iterrows()]
dump("gaokao", rows)

sv = pd.read_parquet(f"{B}/raw/svamp_test.parquet")
rows = [{"id": f"svamp-{r['ID']}", "prompt": PROMPT.format(q=r["question_concat"]),
         "answer": str(r["Answer"])} for _, r in sv.iterrows()]
dump("svamp300", rows)
