#!/bin/bash
export CUDA_HOME=/home/ubuntu/miniconda3/envs/sglang
export CPATH=/home/ubuntu/miniconda3/envs/sglang/include:/home/ubuntu/miniconda3/envs/sglang/targets/x86_64-linux/include
export LIBRARY_PATH=/home/ubuntu/miniconda3/envs/sglang/lib:/home/ubuntu/miniconda3/envs/sglang/targets/x86_64-linux/lib:/usr/lib/wsl/lib
export PATH=/home/ubuntu/miniconda3/envs/sglang/bin:$PATH
exec ~/miniconda3/envs/sglang/bin/python -m sglang.launch_server "$@"
