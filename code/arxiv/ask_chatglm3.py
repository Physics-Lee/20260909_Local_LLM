"""ChatGLM3-6B 专用: 绕开 transformers generate() (新版缓存机制与其 2023 代码不兼容),
直接手写采样循环, 用模型原生 tuple 格式 KV cache。
用法: python ask_chatglm3.py <question> <out.json> [max_new_tokens]
"""
import json, sys, time
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/mnt/c/20260909_Repositories/20260909_Local_LLM/models/chatglm3-6b"
question = sys.argv[1] if len(sys.argv) > 1 else "How to prove Basel Problem?"
out_json = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/basel_chatglm3_reply.json"
MAX_NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
TEMP, TOP_P = 0.6, 0.95  # ChatGLM3 官方推荐采样参数

cfg = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=True)
if not hasattr(cfg, "max_length"):  # 老 chatglm 代码依赖 transformers<5 的 config.max_length
    cfg.max_length = getattr(cfg, "seq_length", 8192)

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, config=cfg, dtype=torch.bfloat16, device_map={"": 0},
    low_cpu_mem_usage=True, trust_remote_code=True).eval()
try:  # 只在构造期需要, 留着无害但删掉干净
    del cfg.max_length
except Exception:
    pass
print(f"LOADED in {time.time()-t0:.0f}s", flush=True)

STOP_IDS = {2, 64007, 64791}  # </s> <|user|> <|observation|>
prompt = f"<|user|>\n{question}<|assistant|>\n"
ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
pos = torch.arange(ids.shape[1], device=model.device).unsqueeze(0)

past = None
t0 = time.time()
generated = []
with torch.inference_mode():
    for step in range(MAX_NEW):
        out = model(input_ids=ids, past_key_values=past, use_cache=True,
                    position_ids=pos, return_dict=True)
        past, ids = out.past_key_values, None  # 之后每步只喂 1 个 token
        pos = torch.tensor([[pos.shape[1] + step]], device=model.device) if step == 0 else pos + 1
        logits = out.logits[:, -1, :].float() / TEMP
        if TOP_P < 1.0:  # top-p 截断采样
            sp, si = torch.sort(torch.softmax(logits, -1), descending=True)
            cum = torch.cumsum(sp, -1)
            mask = cum - sp > TOP_P
            sp[mask] = 0
            sp = sp / sp.sum()
            nid = si[0, torch.multinomial(sp, 1)].item()
        else:
            nid = torch.multinomial(torch.softmax(logits, -1), 1).item()
        if nid in STOP_IDS:
            break
        generated.append(nid)
        ids = torch.tensor([[nid]], device=model.device)

dt = time.time() - t0
text = tok.decode(generated, skip_special_tokens=True)
n = len(generated)
json.dump({"content": text.strip(), "completion_tokens": n,
           "finish": "eos" if n < MAX_NEW else "length",
           "seconds": round(dt, 1), "tok_s": round(n / dt, 2)},
          open(out_json, "w"), ensure_ascii=False, indent=1)
print(f"DONE {n} tokens in {dt:.0f}s = {n/dt:.2f} tok/s", flush=True)
print("===CONTENT===")
print(text.strip())
