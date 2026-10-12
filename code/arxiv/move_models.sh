#!/bin/bash
set -e
SRC="/mnt/c/20260909_Repositories/20260909_Local_LLM/models"
DST="/home/ubuntu/models"
mkdir -p "$DST"
cp -rv "$SRC/chatglm3-6b" "$SRC/opt-6.7b" "$DST/" > /home/ubuntu/move_models.log 2>&1
echo "=== verify ==="
du -sh "$DST/chatglm3-6b" "$DST/opt-6.7b"
echo "file counts (src vs dst):"
find "$SRC/chatglm3-6b" -type f | wc -l
find "$DST/chatglm3-6b" -type f | wc -l
find "$SRC/opt-6.7b" -type f | wc -l
find "$DST/opt-6.7b" -type f | wc -l
