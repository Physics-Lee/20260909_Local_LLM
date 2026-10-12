import json, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out_json, mode, question = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MAX_NEW = int(sys.argv[5]) if len(sys.argv) > 5 else 2048

def load_tok(md):
    try:
        return AutoTokenizer.from_pretrained(md)
    except Exception as e:
        print("native tok failed:", str(e)[:150], "-> trust_remote_code", flush=True)
        return AutoTokenizer.from_pretrained(md, trust_remote_code=True)

def load_model(md):
    try:
        return AutoModelForCausalLM.from_pretrained(
            md, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True)
    except Exception as e:
        print("native model failed:", str(e)[:150], "-> trust_remote_code", flush=True)
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg = AutoConfig.from_pretrained(md, trust_remote_code=True)
        if not hasattr(cfg, "max_length"):  # 老 chatglm 代码依赖 transformers<5 的 config.max_length
            cfg.max_length = getattr(cfg, "seq_length", 8192)
        mcls = get_class_from_dynamic_module(
            "modeling_chatglm.ChatGLMForConditionalGeneration", md)
        if not hasattr(mcls, "all_tied_weights_keys"):  # transformers>=5 加载器需要
            mcls.all_tied_weights_keys = {}
        return AutoModelForCausalLM.from_pretrained(
            md, config=cfg, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
            trust_remote_code=True)

tok = load_tok(model_dir)
model = load_model(model_dir)
model.eval()
# 补丁属性只在构造时需要, 留着会被 transformers>=5 的 generate() 拒绝
if getattr(model.config, "max_length", None) is not None:
    try:
        del model.config.max_length
    except AttributeError:
        model.config.max_length = None
print("LOADED", flush=True)
# 老 chatglm 的 config 叫 num_layers, 新 transformers 的 KV cache 要 num_hidden_layers
if not hasattr(model.config, "num_hidden_layers") and hasattr(model.config, "num_layers"):
    model.config.num_hidden_layers = model.config.num_layers

if mode == "chat":
    try:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False)
    except Exception:
        prompt = f"<|user|>\n{question}<|assistant|>\n"
    gen = dict(max_new_tokens=MAX_NEW, do_sample=True, temperature=0.6, top_p=0.95,
               pad_token_id=tok.eos_token_id)
else:  # base: 无对话能力的续写格式
    prompt = f"Question: {question}\nAnswer:"
    gen = dict(max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)

if mode == "chat":
    # 老 remote-code 模型不认 transformers>=4.5x generate() 注入的 DynamicCache,
    # 覆盖该方法跳过注入, 让模型用自己的 tuple 格式 KV cache (legacy 通道兼容)
    model._prepare_cache_for_generation = lambda *a, **k: a[1]
    # 旧代码的 _update_model_kwargs_for_generation 引用这个在 4.5x 已删除的方法
    def _extract_past(outputs, standardize_cache_format=False):
        if isinstance(outputs, dict) and "past_key_values" in outputs:
            past = outputs["past_key_values"]
        elif isinstance(outputs, tuple) and len(outputs) > 1:
            past = outputs[1]
        else:
            past = None
        return past
    model._extract_past_from_model_output = _extract_past
    # 4.5x 基类的 cache 处理会把它变成 (keys元组, values元组), 老模型只认每层 (k,v),
    # 在 update 返回后重组回 28 层 x (k,v) 的原生格式
    from functools import wraps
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

inputs = tok(prompt, return_tensors="pt").to(model.device)
t0 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, **gen)
dt = time.time() - t0

n = out.shape[1] - inputs["input_ids"].shape[1]
text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
finish = "eos" if n < MAX_NEW else "length"
json.dump({"content": text.strip(), "completion_tokens": n, "finish": finish,
           "seconds": round(dt, 1), "tok_s": round(n / dt, 2)},
          open(out_json, "w"), ensure_ascii=False, indent=1)
print(f"DONE {n} tokens in {dt:.0f}s = {n/dt:.2f} tok/s finish={finish}", flush=True)
print("===CONTENT===")
print(text.strip())
