from modelscope.hub.api import HubApi
api = HubApi()
for name in ["unsloth/Qwen3.8-27B-GGUF", "QuantFactory/Qwen3.8-27B-GGUF",
             "bullerwins/Qwen3.8-27B-GGUF", "GSQ-RCO/Qwen3.8-27B-GGUF"]:
    try:
        files = api.get_model_files(name)
        ggufs = [f["Path"] for f in files if f["Path"].endswith(".gguf")]
        print("EXISTS:", name, "| files:", len(ggufs))
        for g in ggufs[:20]:
            print("   ", g)
    except Exception:
        print("NO:", name)
