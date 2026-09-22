# 本地 LLM 环境（RTX 4090 Laptop 16GB / 32GB RAM / WSL2）

> 2026-09 构建完成。WSL2 Ubuntu 26.04 + 双推理引擎 + 数学评测流水线。

## 一、服务一览（systemd 托管，崩溃自动重启）

| 服务 | 端口 | 内容 | 状态文件 |
|---|---|---|---|
| `vllm` | 8000 | vLLM 0.28.0 + safetensors 模型 | `/etc/systemd/system/vllm.service`（本仓库 `vllm.service` 为母本） |
| `llama` | 8001 | llama.cpp CUDA 自编译 + GGUF 模型 | `/etc/systemd/system/llama.service`（母本 `llama.service`） |

**两服务不可同时开**（抢显存）。切换：

```bash
sudo systemctl stop llama && sudo systemctl start vllm   # 用 vLLM 系模型
sudo systemctl stop vllm && sudo systemctl start llama   # 用 Qwen3.8-27B GGUF
```

服务配置改动后需：`sudo systemctl daemon-reload && sudo systemctl restart <服务名>`

## 二、模型清单（~/models/）

### ✅ 可用
| 模型 | 引擎 | 大小 | 备注 |
|---|---|---|---|
| Qwen3.5-4B (BF16) | vLLM | 8.8G | 多模态，非思考基准最强性价比 |
| Qwen3-8B-AWQ | vLLM | 5.7G | |
| Qwen3-14B-AWQ | vLLM | 9.4G | 纯文本质量上限（思考模式） |
| Qwen3.8-27B GGUF IQ3_XXS | llama.cpp | 10.9G | 约 30 t/s（8K ctx）；**必须 8K 上下文**（32K 会掉速到 4 t/s） |

### ❌ 跑不了（safetensors 架构死结，等引擎修复）
Qwen3.5-9B（19G）、Qwen3.8-27B-AWQ（20G）、Qwen3.5-35B-A3B-GPTQ（23G）——
GDN 线性注意力 + MoE 定制 kernel 不支持 vLLM/SGLang 的 CPU offload，权重又装不进 16GB。
（合计约 62G，确认不要可删；删后需 `Optimize-VHD` 压缩 vhdx 才还空间给 Windows）

## 三、vLLM 换模型

改 `/etc/systemd/system/vllm.service` 的 `ExecStart` 路径后重启。已知可用配置：

```bash
# 思考模式长推理（AIME 级）
vllm serve <模型路径> --gpu-memory-utilization 0.85 --max-model-len 16384 --enforce-eager --kv-cache-dtype fp8
# 普通对话
vllm serve <模型路径> --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager
```

注意：`max_tokens` 请求参数不能超过服务的 `--max-model-len`，否则 400。

## 四、已知坑（全部踩过）

1. **Windows 桌面占 1.3GB 显存** → `--gpu-memory-utilization 0.85`（0.92 会启动失败）
2. **vLLM V2 runner 在 WSL2 报 UVA 错** → `VLLM_USE_V2_MODEL_RUNNER=0`
3. **torch.compile 的 combo-kernel 在 WSL 崩** → `--enforce-eager`（损失约 10-20% 速度）
4. **FlashInfer JIT 缺头/库** → vllm conda 环境补装 `libcurand-dev`，service 里配 `LIBRARY_PATH`/`CPATH`（见 vllm.service）
5. **Qwen3.5/3.8 思考极长** → API 传 `chat_template_kwargs: {"enable_thinking": false}`，或 llama.cpp 用 `--reasoning-budget`
6. **思考模型禁用贪心解码** → 用官方采样参数（temp=1.0, top_p=0.95, presence_penalty=1.5），否则重复循环可吞 3 万+ token
7. **WSL 闲置自动关闭会杀后台进程** → 长任务用 systemd 服务跑，不要 nohup
8. **WSL 重启后两个服务都自启抢显存** → 跑评测前先检查 `systemctl is-active llama vllm`
9. **`.wslconfig`**：内存 24GB + swap 16GB（`C:\Users\70706\.wslconfig`）

## 五、数学评测流水线

```bash
# 数据已就绪（~/bench/）：gsm8k300 / math250 / aime24 / aime25 / cmath300
~/miniconda3/envs/vllm/bin/python bench.py --port 8000 --model <模型路径或别名> \
  --tasks bench/gsm8k300.jsonl --out bench/r_xxx.json \
  --conc 16 --max-tokens 1536 \
  [--thinking --official-sampling]   # 思考模式 + 官方采样参数
```

- 评分：提取 `\boxed{}`（缺省取最后数字），数值/分数/sympy 等价判断
- llama.cpp 服务并发上限 4 slots，`--conc 4`
- 原始结果在 `~/bench/r_*.json`

## 六、基准成绩速览（非思考、贪心、2026-09 实测）

| 模型 | GSM8K | MATH250 | AIME24 | AIME25 |
|---|---|---|---|---|
| Qwen3.5-4B | 92.7% | 75.2% | 30.0% | 33.3% |
| Qwen3-8B-AWQ | 91.0% | 71.6% | 23.3% | 13.3% |
| Qwen3-14B-AWQ | 90.7% | 75.2% | 20.0% | 26.7% |
| Qwen3.8-27B IQ3 | 93.7% | 75.6% | 20.0% | 26.7% |

思考模式 AIME24（3.5-4B）：贪心 36.7% → **官方采样参数 70.0%**。
教训：**思考模型必须用采样参数**；官方"高分"口径是 avg@64 采样平均。

## 七、环境要点

- Miniconda：`~/miniconda3`，环境 `vllm`（py3.12 + vLLM 0.28 + flashinfer 修复）、`sglang`（0.5.19）
- CUDA 编译工具：vllm 环境内置 nvcc 13.0；llama.cpp 编译脚本 `build_llamacpp.sh`（`GGML_CUDA_NO_VMM=ON`）
- conda/pip 源：清华；模型源：ModelScope（hf-mirror 不稳定）
- 数据集下载走 `hf-mirror.com/datasets/<repo>/resolve/main/<file>`，直连 curl
