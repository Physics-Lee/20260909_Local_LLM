import json, os

ZH_PREFIX = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{} 中。\n\n"
EN_PREFIX = "Solve the following math problem step by step, and put your final answer in \\boxed{}.\n\n"
B = os.path.join(os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench"), "tasks")

# English task files: rebuild from zh task files by swapping the instruction prefix
pairs = [("gsm8k300", "gsm8k300"), ("math250", "math250"),
         ("aime24", "aime24"), ("aime25", "aime25"), ("cmath300", "cmath300"),
         ("amc83", "amc83"), ("aime83_24_250", "aime83_24_250"), ("aime26", "aime26"),
         ("aime22_24", "aime22_24"), ("aime22", "aime22"), ("aime23", "aime23"),
         ("omni250", "omni250"), ("olymp250", "olymp250"),
         ("svamp300", "svamp300")]
for src, dst in pairs:
    rows = [json.loads(l) for l in open(f"{B}/{src}.jsonl", encoding="utf-8")]
    with open(f"{B}/{dst}_en.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            assert r["prompt"].startswith(ZH_PREFIX), r["id"]
            en_prompt = EN_PREFIX + r["prompt"][len(ZH_PREFIX):]
            f.write(json.dumps({"id": r["id"] + "-en", "prompt": en_prompt,
                                "answer": r["answer"]}, ensure_ascii=False) + "\n")
    print(dst + "_en", len(rows))

# 100-item subsets for slow transformers models (chatglm3, K2)
for name in ["gsm8k300_en", "math250_en", "cmath300_en"]:
    rows = [json.loads(l) for l in open(f"{B}/{name}.jsonl", encoding="utf-8")][:100]
    sub = name.replace("300", "100").replace("250", "100")
    with open(f"{B}/{sub}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(sub, len(rows))
