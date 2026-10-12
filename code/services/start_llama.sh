#!/bin/bash
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
exec /home/ubuntu/llama.cpp/build/bin/llama-server "$@"
