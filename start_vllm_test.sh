#!/bin/bash
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:$PATH
exec ~/miniconda3/envs/vllm/bin/vllm serve "$@"
