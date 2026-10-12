import json, os, sys, time, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = sys.argv[1]          # model dir
QUANT = sys.argv[2]          # nf4 | bf16
LANG  = sys.argv[3]          # zh | en
OUTTAG = sys.argv[4]         # output tag
BENCH = "/home/ubuntu/bench/tasks"
OUT = "/home/ubuntu/bench/results/tf_results"
os.makedirs(OUT, exist_ok=True)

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

print("loading tokenizer...", flush=True)
try:
    tok = AutoTokenizer.from_pretrained(MODEL)
except Exception as e:
    print("tok fallback trust_remote_code:", str(e)[:100], flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

print(f"loading model ({QUANT})...", flush=True)
if QUANT == "nf4":
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0},
        low_cpu_mem_usage=True, trust_remote_code=True)
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, trust_remote_code=True)
model.eval()
print("MODEL_READY", flush=True)

def gen(item, max_new):
    msgs = [{"role": "user", "content": item["prompt"]}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
    except Exception:
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        except Exception:
            prompt = item["prompt"]
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    if "token_type_ids" in inputs: inputs.pop("token_type_ids")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id or tok.pad_token_id)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, time.time() - t0

suf = "_en" if LANG == "en" else ""
tasks = [(f"gsm8k100", f"{BENCH}/gsm8k100{suf}.jsonl" if LANG == "en" else f"{BENCH}/gsm8k300.jsonl", 100, 1024),
         (f"math100",  f"{BENCH}/math100{suf}.jsonl" if LANG == "en" else f"{BENCH}/math250.jsonl", 100, 1536),
         (f"aime24",   f"{BENCH}/aime24{suf}.jsonl", 30, 4096),
         (f"cmath100", f"{BENCH}/cmath100{suf}.jsonl" if LANG == "en" else f"{BENCH}/cmath300.jsonl", 100, 512)]

for name, path, n, max_new in tasks:
    items = [json.loads(l) for l in open(path, encoding="utf-8")][:n]
    outp = f"{OUT}/{OUTTAG}_{name}_{LANG}.json"
    results = []
    t0 = time.time()
    for i, it in enumerate(items):
        try:
            text, dt = gen(it, max_new)
            pred = extract_boxed(text)
            if pred is None: pred = last_number(text)
            ok = grade(pred, it["answer"])
            results.append({"id": it["id"], "ok": ok, "pred": pred, "gold": it["answer"],
                            "sec": round(dt, 1), "err": None})
        except Exception as e:
            results.append({"id": it["id"], "ok": False, "pred": None, "gold": it["answer"],
                            "sec": 0, "err": str(e)[:150]})
        if (i + 1) % 10 == 0 or i + 1 == len(items):
            acc = sum(1 for r in results if r["ok"]) / len(results)
            print(f"[{name} {i+1}/{len(items)}] acc={acc:.3f} elapsed={time.time()-t0:.0f}s", flush=True)
    acc = sum(1 for r in results if r["ok"]) / len(results)
    json.dump({"accuracy": acc, "n": len(results), "total_sec": round(time.time()-t0,1),
               "results": results}, open(outp, "w"), ensure_ascii=False, indent=1)
    print(f"[{OUTTAG} {name} {LANG} DONE] accuracy={acc:.4f}", flush=True)

print("ALL_DONE", flush=True)
