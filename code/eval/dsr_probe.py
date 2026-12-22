#!/usr/bin/env python3
"""DeepScaleR-1.5B probe: completions route with explicit <think> prefill.
Its chat template is R1-distill style and ignores enable_thinking kwargs; the
Sep run r_dsr15_aime24_think.json scored 0/30 with long reasoning present but
broken answer extraction. This probes whether forcing the think block start +
model-card sampling (temp 0.6 / top_p 0.95) fixes grading.
Grading functions identical to bench.py."""
import json, re, time, threading
from concurrent.futures import ThreadPoolExecutor
import requests
from transformers import AutoTokenizer

MDIR = "/home/ubuntu/models/deepscaler-1.5b"
TASK = "/home/ubuntu/bench/tasks/aime24.jsonl"
OUT = "/home/ubuntu/bench/results/r_dsr15_aime24_prefill.json"
PORT = 8000
CONC = 8
MAXT = 15000

tok = AutoTokenizer.from_pretrained(MDIR)

def build(prompt):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                tokenize=False, add_generation_prompt=True)
    return s + "<think>\n"

def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    return m[-1].strip() if m else None

def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1] if nums else None

def norm(s):
    if s is None: return None
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"\\?(text|mathrm)\{", "", s).replace("}", "").rstrip(".")
    return s

def grade(pred, gold):
    p, g = norm(pred), norm(gold)
    if p is None: return False
    if p == g: return True
    try:
        if abs(float(p) - float(g)) < 1e-6: return True
    except Exception: pass
    try:
        from fractions import Fraction
        if abs(float(Fraction(p)) - float(Fraction(g))) < 1e-6: return True
    except Exception: pass
    return False

def run_item(item):
    t0 = time.time()
    try:
        r = requests.post(f"http://localhost:{PORT}/v1/completions",
            headers={"Content-Type": "application/json"},
            json={"model": MDIR, "prompt": build(item["prompt"]), "max_tokens": MAXT,
                  "temperature": 0.6, "top_p": 0.95},
            timeout=3600)
        r.raise_for_status()
        text = r.json()["choices"][0].get("text") or ""
        pred = extract_boxed(text)
        if pred is None: pred = last_number(text.split("\\boxed")[-1]) if "\\boxed" in text else last_number(text)
        ok = grade(pred, item["answer"])
        return {"id": item["id"], "ok": ok, "pred": pred, "gold": item["answer"],
                "gen_len": len(text), "sec": round(time.time()-t0, 1), "err": None}
    except Exception as e:
        return {"id": item["id"], "ok": False, "pred": None, "gold": item["answer"],
                "gen_len": 0, "sec": round(time.time()-t0, 1), "err": str(e)[:200]}

def main():
    items = [json.loads(l) for l in open(TASK, encoding="utf-8")]
    print(f"[dsr_probe] {len(items)} items, conc={CONC}", flush=True)
    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        for r in ex.map(run_item, items):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[{len(results)}/{len(items)}] elapsed={time.time()-t0:.0f}s", flush=True)
    acc = sum(1 for x in results if x["ok"]) / len(results)
    out = {"accuracy": acc, "n": len(results), "total_sec": round(time.time()-t0, 1), "results": results}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"[DONE] accuracy={acc:.4f} in {out['total_sec']}s", flush=True)

if __name__ == "__main__":
    main()
