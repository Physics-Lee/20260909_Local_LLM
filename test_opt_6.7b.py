# -*- coding: utf-8 -*-
"""OPT-6.7B 本机推理测试：自动分配 GPU/CPU，跑几个 prompt 并统计速度。"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"C:\20260909_Repositories\20260909_Local_LLM\models\opt-6.7b"

print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | 显存空闲 {free/2**30:.1f} / {total/2**30:.1f} GiB")

print("加载模型中（fp16，device_map=auto，放不进显存的层自动落到内存）...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
)
print(f"模型加载完成，耗时 {time.time()-t0:.1f}s")

if hasattr(model, "hf_device_map"):
    from collections import Counter
    print("层设备分布:", dict(Counter(str(v) for v in model.hf_device_map.values())))

prompts = [
    "The capital of France is",
    "人工智能是",
    "def quicksort(arr):",
]

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=64, do_sample=True, top_p=0.9,
            temperature=0.8, pad_token_id=tokenizer.eos_token_id,
        )
    dt = time.time() - t0
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print(f"\n=== Prompt: {prompt!r}")
    print(text.replace("\n", " ")[:400])
    print(f"--- 生成 {n_new} 个新 token 用时 {dt:.1f}s ≈ {n_new/dt:.2f} token/s")

print("\n测试完成 ✔")
