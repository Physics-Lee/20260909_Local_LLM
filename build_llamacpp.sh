#!/bin/bash
set -e
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:$PATH
export CPATH=/home/ubuntu/miniconda3/envs/vllm/include:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=/home/ubuntu/miniconda3/envs/vllm/lib:/home/ubuntu/miniconda3/envs/vllm/targets/x86_64-linux/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cd /home/ubuntu/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /home/ubuntu/llamacpp_build.log 2>&1
cmake --build build --config Release -j32 >> /home/ubuntu/llamacpp_build.log 2>&1
echo "BUILD_OK"
ls -la build/bin/llama-server
