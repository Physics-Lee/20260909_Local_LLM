#!/bin/bash
export CUDA_HOME=/home/ubuntu/miniconda3/envs/vllm
export PATH=/home/ubuntu/miniconda3/envs/vllm/bin:$PATH
export VLLM_USE_V2_MODEL_RUNNER=0
exec ~/miniconda3/envs/vllm/bin/vllm serve "$@"
