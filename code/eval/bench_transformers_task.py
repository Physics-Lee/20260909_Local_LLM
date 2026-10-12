#!/usr/bin/env python3
"""Task-parameterized transformers bench (NF4/BF16, greedy) for models vLLM can't serve.
Grading identical to bench_transformers2.py. Usage:
  bench_transformers_task.py <model_dir> <nf4|bf16> <task.jsonl> <out.json> [--max-new N] [--n K] [--tag T]
"""
import argparse, json, os, re, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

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

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("quant", choices=["nf4", "bf16"])
ap.add_argument("task"); ap.add_argument("out")
ap.add_argument("--max-new", type=int, default=4096)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--offset", type=int, default=0,
                help="start index within the task file (chunked runs; offset+n 可小于文件总长)")
ap.add_argument("--tag", default="tf")
ap.add_argument("--skip-modules", default="",
                help="comma list for bnb llm_int8_skip_modules; bypasses v5 tied-weight "
                     "introspection that legacy remote code (e.g. chatglm3) fails")
ap.add_argument("--sampling", action="store_true",
                help="官方采样参数（temp=1.0, top_p=0.95, top_k=20, do_sample）；缺省贪心 temp=0")
ap.add_argument("--thinking", action="store_true",
                help="chat template 传 enable_thinking=True（模板不支持时自动回退）")
a = ap.parse_args()

items = [json.loads(l) for l in open(a.task, encoding="utf-8")]
items = items[a.offset:]
if a.n: items = items[:a.n]
print(f"[tf-bench] {a.tag}: {len(items)} items from {a.task} (offset={a.offset})", flush=True)

# 断点续跑：partial 检查点每 25 题落盘；重启后从断点继续（防误杀/断电丢整任务）
partial_path = a.out + ".partial"
results, t0 = [], time.time()
if os.path.exists(partial_path):
    try:
        results = json.load(open(partial_path))["results"]
        print(f"[tf-bench] resume from partial: {len(results)} items done", flush=True)
    except Exception:
        results = []
t0 -= sum(r.get("sec", 0) for r in results)

def flush_partial():
    json.dump({"accuracy": (sum(1 for r in results if r["ok"]) / len(results)) if results else 0,
               "n": len(results), "partial": True, "results": results},
              open(partial_path, "w"), ensure_ascii=False, indent=1)

print("loading tokenizer...", flush=True)
tok = None
for trc in (False, True):
    try:
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=trc)
        break
    except Exception as e:
        print(f"tok trust_remote_code={trc} failed: {str(e)[:120]}", flush=True)
assert tok is not None, "tokenizer load failed"

print(f"loading model ({a.quant})...", flush=True)
kwargs = dict(device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True)
if a.quant == "nf4":
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    if a.skip_modules:
        kwargs["quantization_config"].llm_int8_skip_modules = a.skip_modules.split(",")
else:
    kwargs["dtype"] = torch.bfloat16
model = None
try:
    model = AutoModelForCausalLM.from_pretrained(a.model, **kwargs)
except Exception as e:
    print(f"AutoModelForCausalLM failed: {str(e)[:200]}", flush=True)
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, **kwargs)
    except Exception as e2:
        print(f"AutoModelForImageTextToText failed: {str(e2)[:200]}", flush=True)
assert model is not None, "model load failed"
model.eval()
# chatglm3 legacy 远程代码（4.x 元组 cache：每层 (k,v)，布局 [s,b,h,d]，cat dim=0）与 transformers 5.x
# 注入的 DynamicCache（[b,h,s,d]）不兼容。垫片：空 cache 判假（其 encoder 对 falsy 的 kv_caches 会
# 退化成全 None 列表，干净走无 past 路径）；步进 ≥2 起模型自产的元组 presents 原生回灌，无需干预。
# 恢复 use_cache 后比无 cache 重算快约 10 倍、显存降约 10 倍——4090 16G 上无 cache 跑 aime 会把
# vGPU 撑爆连带杀死 WSL VM（2026-10-09 两次实锤）。
if "chatglm" in str(getattr(model.config, "model_type", "")).lower():
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "_legacy_kv_patched"):
        def _legacy_len(self):
            if hasattr(self, "layers"):
                return sum(1 for l in self.layers if getattr(l, "keys", None) is not None)
            return len(self.key_cache)
        def _legacy_getitem(self, idx):
            layer = self.layers[idx] if hasattr(self, "layers") else None
            if layer is not None:
                k, v = layer.keys, layer.values
                if k is None or v is None:
                    raise IndexError(f"cache layer {idx} empty")
                return (k.permute(2, 0, 1, 3), v.permute(2, 0, 1, 3))  # [b,h,s,d]→[s,b,h,d]
            return (self.key_cache[idx], self.value_cache[idx])
        DynamicCache.__len__ = _legacy_len
        DynamicCache.__bool__ = lambda self: _legacy_len(self) > 0
        DynamicCache.__getitem__ = _legacy_getitem
        DynamicCache._legacy_kv_patched = True
        print("[cache-shim] DynamicCache legacy-tuple shim applied (chatglm)", flush=True)
print("MODEL_READY", flush=True)

def gen(item, max_new):
    msgs = [{"role": "user", "content": item["prompt"]}]
    tpl_kw = {"enable_thinking": bool(a.thinking)}
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, **({"enable_thinking": False} if not a.thinking else tpl_kw))
    except Exception:
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                             **({"enable_thinking": True} if a.thinking else {}))
        except Exception:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) \
                if hasattr(tok, "chat_template") else item["prompt"]
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    if "token_type_ids" in inputs: inputs.pop("token_type_ids")
    gen_kwargs = {"max_new_tokens": max_new, "do_sample": False,
                  "pad_token_id": tok.eos_token_id or tok.pad_token_id}
    if a.sampling:
        # 官方采样口径（presence_penalty 在 HF generate 无对应项，其余对齐）
        gen_kwargs.update({"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20})
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, time.time() - t0

for i, it in enumerate(items):
    if i < len(results):
        continue  # 断点续跑：已完成（来自 partial）
    try:
        text, dt = gen(it, a.max_new)
        pred = extract_boxed(text)
        if pred is None: pred = last_number(text)
        ok = grade(pred, it["answer"])
        results.append({"id": it["id"], "ok": ok, "pred": pred, "gold": it["answer"],
                        "gen_len": len(text), "sec": round(dt, 1), "err": None})
        if i < 2:
            print(f"[{a.tag} sample {i}] pred={pred!r} gold={it['answer']!r} head={text[:200]!r}", flush=True)
    except Exception as e:
        results.append({"id": it["id"], "ok": False, "pred": None, "gold": it["answer"],
                        "gen_len": 0, "sec": 0, "err": str(e)[:150]})
    if (i + 1) % 5 == 0 or i + 1 == len(items):
        acc = sum(1 for r in results if r["ok"]) / len(results)
        print(f"[{a.tag} {i+1}/{len(items)}] acc={acc:.3f} elapsed={time.time()-t0:.0f}s", flush=True)
    if (i + 1) % 25 == 0:
        flush_partial()

acc = sum(1 for r in results if r["ok"]) / len(results)
json.dump({"accuracy": acc, "n": len(results), "total_sec": round(time.time()-t0, 1),
           "results": results}, open(a.out, "w"), ensure_ascii=False, indent=1)
if os.path.exists(partial_path):
    os.remove(partial_path)
print(f"[{a.tag} DONE] accuracy={acc:.4f} ({sum(1 for r in results if r['ok'])}/{len(results)}) in {round(time.time()-t0,1)}s", flush=True)
