import json, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "/home/ubuntu/models/k2-horizon-7b"
QUESTION = sys.argv[1] if len(sys.argv) > 1 else "如何证明巴塞尔问题？请给出完整证明。"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/basel_k2_reply.json"
MAX_NEW = 6144

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=quant, device_map={"": 0},
    low_cpu_mem_usage=True, trust_remote_code=True)
print(f"LOADED in {time.time()-t0:.0f}s", flush=True)

msgs = [{"role": "user", "content": QUESTION}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                 tokenize=False, reasoning_effort="medium")
inputs = tok(prompt, return_tensors="pt").to(model.device)
inputs.pop("token_type_ids", None)

torch.cuda.synchronize(); t0 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True,
                         temperature=1.0, top_p=0.95,
                         pad_token_id=tok.eos_token_id)
torch.cuda.synchronize(); dt = time.time() - t0

n = out.shape[1] - inputs["input_ids"].shape[1]
text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
reasoning, content = text, ""
for tag in ("</ifm|think>", "</think>"):
    if tag in text:
        reasoning, content = text.split(tag, 1)
        reasoning = reasoning.split(">", 1)[-1]  # 去掉开头的 <|ifm|think> 之类
        break

finish = "length" if n >= MAX_NEW else "eos"
json.dump({"reasoning": reasoning, "content": content.strip(),
           "completion_tokens": n, "finish": finish,
           "seconds": round(dt, 1), "tok_s": round(n/dt, 2)},
          open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"DONE {n} tokens in {dt:.0f}s = {n/dt:.2f} tok/s, finish={finish}", flush=True)
print("===CONTENT===")
print(content.strip())
