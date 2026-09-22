import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "/home/ubuntu/models/k2-horizon-7b"
mode = sys.argv[1] if len(sys.argv) > 1 else "nf4"

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

if mode == "nf4":
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0},
        low_cpu_mem_usage=True, trust_remote_code=True)
else:  # bf16-offload: 18G BF16 权重装不进 16G 显存, 超出部分落到 CPU
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", dtype="bfloat16", low_cpu_mem_usage=True,
        trust_remote_code=True, max_memory={0: "13GiB", "cpu": "20GiB"})

dm = getattr(model, "hf_device_map", None)
print("MODE_OK", mode, "device_map:", dm if dm else "cuda:0 (all)", flush=True)

msgs = [{"role": "user", "content": "9.11 和 9.9 哪个大？请给出理由。"}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
inputs.pop("token_type_ids", None)

with torch.inference_mode():  # 短预热
    _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)

torch.cuda.synchronize(); t0 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=320, do_sample=True,
                         temperature=1.0, top_p=0.95)
torch.cuda.synchronize(); dt = time.time() - t0

n = out.shape[1] - inputs["input_ids"].shape[1]
print(f"SPEED {n} tokens in {dt:.1f}s = {n/dt:.1f} tok/s")
print("VRAM_GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
print("---- OUTPUT ----")
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)[:2000])
