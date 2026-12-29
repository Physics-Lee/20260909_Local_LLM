#!/bin/bash
set -e
D="${BENCH_HOME:-$HOME/bench}/raw"   # WSL side; override BENCH_HOME to relocate
mkdir -p "$D" && cd "$D"
B=https://hf-mirror.com/datasets
curl -sL --max-time 300 "$B/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet" -o gsm8k.parquet
curl -sL --max-time 300 "$B/HuggingFaceH4/MATH-500/resolve/main/test.jsonl" -o math500.jsonl
curl -sL --max-time 300 "$B/HuggingFaceH4/aime_2024/resolve/main/data/train-00000-of-00001.parquet" -o aime24.parquet
curl -sL --max-time 300 "$B/AI-MO/aimo-validation-aime/resolve/main/data/train-00000-of-00001.parquet" -o aime22_24.parquet
curl -sL --max-time 300 "$B/yentinglin/aime_2025/resolve/main/data/train-00000-of-00001-243207c6c994e1bd.parquet" -o aime25.parquet || true
curl -sL --max-time 300 "$B/AI-MO/aimo-validation-amc/resolve/main/data/train-00000-of-00001.parquet" -o amc.parquet
curl -sL --max-time 300 "$B/di-zhang-fdu/AIME_1983_2024/resolve/main/AIME_Dataset_1983_2024.csv" -o aime83_24.csv
curl -sL --max-time 300 "$B/MathArena/aime_2026/resolve/main/data/train-00000-of-00001.parquet" -o aime26.parquet
curl -sL --max-time 300 "$B/KbsdJames/Omni-MATH/resolve/main/test.jsonl" -o omni.jsonl
curl -sL --max-time 300 "$B/Hothan/OlympiadBench/resolve/main/OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet" -o olymp_en.parquet
curl -sL --max-time 300 "$B/Hothan/OlympiadBench/resolve/main/OlympiadBench/OE_TO_maths_zh_CEE/OE_TO_maths_zh_CEE.parquet" -o olymp_zh_cee.parquet
curl -sL --max-time 300 "$B/Hothan/OlympiadBench/resolve/main/OlympiadBench/OE_TO_maths_zh_COMP/OE_TO_maths_zh_COMP.parquet" -o olymp_zh_comp.parquet
curl -sL --max-time 300 "$B/hails/agieval-gaokao-mathqa/resolve/main/data/test-00000-of-00001.parquet" -o gaokao.parquet
curl -sL --max-time 300 "$B/ChilleD/SVAMP/resolve/main/data/test-00000-of-00001.parquet" -o svamp_test.parquet
ls -la
