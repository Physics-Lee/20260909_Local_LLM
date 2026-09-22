# -*- coding: utf-8 -*-
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="THUDM/chatglm3-6b",
    local_dir=r"C:\20260909_Repositories\20260909_Local_LLM\models\chatglm3-6b",
    allow_patterns=["*.bin", "*.safetensors", "*.json", "*.model", "*.txt", "*.py"],
    endpoint="https://hf-mirror.com",
    max_workers=4,
)
print("DONE:", path)
