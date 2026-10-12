import json, os, sys, time, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from functools import wraps

MODEL = "/home/ubuntu/models/chatglm3-6b"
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
    print("tok fallback:", str(e)[:100], flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

print("loading model (bf16, legacy patches)...", flush=True)
cfg = __import__("transformers").AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
if not hasattr(cfg, "max_length"):
    cfg.max_length = getattr(cfg, "seq_length", 8192)
mcls = get_class_from_dynamic_module("modeling_chatglm.ChatGLMForConditionalGeneration", MODEL)
if not hasattr(mcls, "all_tied_weights_keys"):
    mcls.all_tied_weights_keys = {}
model = AutoModelForCausalLM.from_pretrained(
    MODEL, config=cfg, dtype=torch.bfloat16, device_map={"": 0},
    low_cpu_mem_usage=True, trust_remote_code=True)
model.eval()
try:
    del model.config.max_length
except AttributeError:
    model.config.max_length = None
if not hasattr(model.config, "num_hidden_layers") and hasattr(model.config, "num_layers"):
    model.config.num_hidden_layers = model.config.num_layers

# legacy KV cache compatibility patches (transformers>=4.5x vs chatglm3 remote code)
model._prepare_cache_for_generation = lambda *a, **k: a[1]
def _extract_past(outputs, standardize_cache_format=False):
    if isinstance(outputs, dict) and "past_key_values" in outputs:
        return outputs["past_key_values"]
    elif isinstance(outputs, tuple) and len(outputs) > 1:
        return outputs[1]
    return None
model._extract_past_from_model_output = _extract_past
_orig_update = model._update_model_kwargs_for_generation
@wraps(_orig_update)
def _fix_update(*a, **kw):
    r = _orig_update(*a, **kw)
    pkv = r.get("past_key_values")
    if (isinstance(pkv, tuple) and len(pkv) == 2 and pkv[0] is not None
            and isinstance(pkv[0], (tuple, list))):
        r["past_key_values"] = tuple((k, v) for k, v in zip(pkv[0], pkv[1]))
    return r
model._update_model_kwargs_for_generation = _fix_update
print("MODEL_READY", flush=True)

ZH_PREFIX = "请解决以下数学问题，一步步推理，并把最终答案放在 \\boxed{} 中。\n\n"
EN_PREFIX = "Solve the following math problem step by step, and put your final answer in \\boxed{}.\n\n"

def gen(item, lang, max_new):
    q = item["prompt"]
    q = q[len(ZH_PREFIX):] if q.startswith(ZH_PREFIX) else (q[len(EN_PREFIX):] if q.startswith(EN_PREFIX) else q)
    msgs = [{"role": "user", "content": q}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        prompt = f"<|user|>\n{q}<|assistant|>\n"
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    if "token_type_ids" in inputs: inputs.pop("token_type_ids")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, time.time() - t0

ZH = [f"{BENCH}/gsm8k300.jsonl", f"{BENCH}/math250.jsonl", f"{BENCH}/aime24.jsonl", f"{BENCH}/cmath300.jsonl"]
EN = [f"{BENCH}/gsm8k300_en.jsonl", f"{BENCH}/math250_en.jsonl", f"{BENCH}/aime24_en.jsonl", f"{BENCH}/cmath300_en.jsonl"]
NAMES = ["gsm8k100", "math100", "aime24", "cmath100"]
NS = [100, 100, 30, 100]
MAXNEW = [1024, 1536, 4096, 512]

for lang, files in [("zh", ZH), ("en", EN)]:
    for name, path, n, max_new in zip(NAMES, files, NS, MAXNEW):
        items = [json.loads(l) for l in open(path, encoding="utf-8")][:n]
        outp = f"{OUT}/glm6b_{name}_{lang}.json"
        results = []
        t0 = time.time()
        for i, it in enumerate(items):
            try:
                text, dt = gen(it, lang, max_new)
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
                print(f"[{name}-{lang} {i+1}/{len(items)}] acc={acc:.3f} elapsed={time.time()-t0:.0f}s", flush=True)
    # per-file dump
        acc = sum(1 for r in results if r["ok"]) / len(results)
        json.dump({"accuracy": acc, "n": len(results), "total_sec": round(time.time()-t0,1),
                   "results": results}, open(outp, "w"), ensure_ascii=False, indent=1)
        print(f"[GLM6B {name} {lang} DONE] accuracy={acc:.4f}", flush=True)

print("ALL_GLM_DONE", flush=True)
