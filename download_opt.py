# -*- coding: utf-8 -*-
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="facebook/opt-6.7b",
    local_dir=r"C:\20260909_Repositories\20260909_Local_LLM\models\opt-6.7b",
    allow_patterns=["pytorch_model*", "*.json", "merges.txt"],
    endpoint="https://hf-mirror.com",
    max_workers=4,
)
print("DONE:", path)
