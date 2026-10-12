import traceback, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# --- patch 2: give the legacy remote class the v5 tied-weights bookkeeping ---
p = "/home/ubuntu/models/chatglm3-6b/modeling_chatglm.py"
s = open(p, encoding="utf-8").read()
anchor = '    _no_split_modules = ["GLMBlock"]\n'
add = (
    "\n"
    "    # transformers 5.x tied-weights bookkeeping ({target: source}); legacy remote\n"
    "    # code predates it. chatglm3 has no tied weights: output_layer.weight is\n"
    "    # shipped in the checkpoint, so the correct value is an empty mapping.\n"
    "    all_tied_weights_keys = {}\n"
)
if "all_tied_weights_keys" not in s:
    assert s.count(anchor) == 1, "anchor not found exactly once"
    open(p, "w", encoding="utf-8").write(s.replace(anchor, anchor + add))
    print("PATCH2_APPLIED")
else:
    # fix a previously-inserted wrong mapping: chatglm3 has NO tied weights
    # (output_layer.weight ships in the checkpoint)
    wrong = 'all_tied_weights_keys = {"lm_head.weight": "transformer.embedding.word_embeddings.weight"}'
    if wrong in s:
        open(p, "w", encoding="utf-8").write(s.replace(wrong, "all_tied_weights_keys = {}"))
        print("PATCH2_FIXED_TO_EMPTY")
    else:
        print("PATCH2_ALREADY")

M = "/home/ubuntu/models/chatglm3-6b"
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
try:
    tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(M, quantization_config=q,
            device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True)
    print("LOAD_OK", type(m).__name__)
    msgs = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
    try:
        pr = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        pr = msgs[0]["content"]
    print("TEMPLATE_HEAD:", repr(pr[:120]))
    inp = tok(pr, return_tensors="pt").to(m.device)
    with torch.inference_mode():
        out = m.generate(**inp, max_new_tokens=30, do_sample=False,
                         pad_token_id=tok.eos_token_id or tok.pad_token_id)
    print("GEN_OK:", repr(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)[:200]))
except Exception:
    print(traceback.format_exc()[-2500:])
