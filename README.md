# 本地 LLM 环境（RTX 4090 Laptop 16GB / 32GB RAM / WSL2）

> 2026-09 构建完成。WSL2 Ubuntu 26.04 + 双推理引擎 + 数学评测流水线。

**English summary** — A one-person lab notebook for running small open-weight LLMs on a 16 GB gaming laptop (RTX 4090 Laptop, Windows + WSL2, vLLM + llama.cpp). It is **not a framework** (use lm-evaluation-harness / OpenCompass / EvalScope for that); the reusable parts are the findings, the pitfalls, and a small path-free harness.

- **Benchmark matrix**: 13 models × 7 math benchmarks × 2 decoding protocols (greedy / thinking), all on one machine — [greedy](results/data_stats/20261019_scores_greedy_13x7.png) · [think](results/data_stats/20261019_scores_think_13x7.png) (§六.6)
- **Sampling-variance study**: most AIME gaps between top models are noise. Item-level bootstrap CIs, per-item flip rates, and a calibrated "±10 pp rule" — [significance](results/data_stats/20261022_significance.md) · [item stability](results/data_stats/20261022_item_stability.md) (§八)
- **Factuality matrix**: 8 models on SimpleQA-EN / Chinese-SimpleQA / MMLU-Pro, plus a recognition-vs-recall (MCQ vs cloze) gap of 23–53 pp (§六.7)
- **WSL2 pitfalls**: 9 hard-won gotchas for vLLM / llama.cpp on a 16 GB card (§四) and the full build log ([20260921 notes](docs/20260921_local_llm_benchmark_notes.html))
- **Reusing**: `bench.py`, `bench_facts2.py`, `gvr_probe.py` take paths as arguments; set `BENCH_HOME` / `BENCH_RESULTS` to relocate data (§九). Numbers are 16K-context, avg@1 unless stated, AIME n=30 — **not comparable to public leaderboards**.

## 目录结构

| 目录 | 内容 |
|---|---|
| `code/` | 流水线脚本，按阶段分子文件夹（见下），另含 `arxiv/` 一次性实验脚本存档 |
| `code/data/` | 数据集下载 `dl_*` 与任务文件准备 `prep_*`（含 `prep_avg4.py agg` 聚合） |
| `code/services/` | llama.cpp 编译、27B GGUF 下载、`vllm/llama.service` 母本、启动/换模/健康检查 |
| `code/eval/` | 评测框架（`bench.py` API 路线、`bench_transformers2.py` transformers 路线）与一键跑分封装 |
| `models/` | 模型权重（已 gitignore，仅本机） |
| `results/` | 输出/结果文件（`results/arxiv/` 为杂散临时文件存档） |
| `docs/` | 笔记文档（`20260921_local_llm_benchmark_notes.html` 折腾全记录；`20260928_repo_structure_note.html` 结构重组笔记） |

> `docs/` 文件命名规范：`yyyymmdd_英文描述.html`（日期 + 内容概要，如 `20260921_local_llm_benchmark_notes.html`），不新建子文件夹。

## 一、服务一览（systemd 托管，崩溃自动重启）

| 服务 | 端口 | 内容 | 状态文件 |
|---|---|---|---|
| `vllm` | 8000 | vLLM 0.28.0 + safetensors 模型 | `/etc/systemd/system/vllm.service`（本仓库 `code/services/vllm.service` 为母本） |
| `llama` | 8001 | llama.cpp CUDA 自编译 + GGUF 模型 | `/etc/systemd/system/llama.service`（母本 `code/services/llama.service`） |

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
4. **FlashInfer JIT 缺头/库** → vllm conda 环境补装 `libcurand-dev`，service 里配 `LIBRARY_PATH`/`CPATH`（见 code/services/vllm.service）
5. **Qwen3.5/3.8 思考极长** → API 传 `chat_template_kwargs: {"enable_thinking": false}`，或 llama.cpp 用 `--reasoning-budget`
6. **思考模型禁用贪心解码** → 用官方采样参数（temp=1.0, top_p=0.95, presence_penalty=1.5），否则重复循环可吞 3 万+ token
7. **WSL 闲置自动关闭会杀后台进程** → 长任务用 systemd 服务跑，不要 nohup
8. **WSL 重启后两个服务都自启抢显存** → 跑评测前先检查 `systemctl is-active llama vllm`
9. **`.wslconfig`**：内存 24GB + swap 16GB（`C:\Users\70706\.wslconfig`）

## 五、数学评测流水线

**提示词模板存档在 `docs/prompts.json`**（复现评测时必须使用其中的 `math_zh` 模板字符串，勿手动重打）。
已完成的评测全部使用：中文指令「请解决以下数学问题，一步步推理，并把最终答案放在 \boxed{} 中。」+ 数据集题目原文；
解码协议分两种——非思考（贪心，temp=0）与思考（官方采样：temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5）。

```bash
# 数据已就绪（~/bench/）：gsm8k300 / math250 / aime24 / aime25 / cmath300 / amc83 / aime83_24_250 / aime26 / aime22_24 / omni250 / olymp250 / olymp_zh_comp / olymp_zh_cee250 / gaokao / svamp300
~/miniconda3/envs/vllm/bin/python bench.py --port 8000 --model <模型路径或别名> \
  --tasks bench/tasks/gsm8k300.jsonl --out bench/results/r_xxx.json \
  --conc 16 --max-tokens 1536 \
  [--thinking --official-sampling]   # 思考模式 + 官方采样参数
```

- 评分：提取 `\boxed{}`（缺省取最后数字），数值/分数/sympy 等价判断
- llama.cpp 服务并发上限 4 slots，`--conc 4`（27B 思考模式必须 `--conc 1`）
- 原始结果在 `~/bench/results/r_*.json`；transformers 路线（vLLM 不兼容的模型）用 `code/eval/bench_transformers2.py <模型目录> nf4|bf16 zh|en <标签>`（初版 `bench_transformers.py` 为 K2 硬编码）
- `code/data/prep_avg4.py agg` 可把多采样结果聚合为 avg@k / pass@k

## 六、基准成绩速览（非思考、贪心、2026-09 实测）

| 模型 | GSM8K | MATH250 | AIME24 | AIME25 |
|---|---|---|---|---|
| Qwen3.5-4B | 92.7% | 75.2% | 30.0% | 33.3% |
| Qwen3-8B-AWQ | 91.0% | 71.6% | 23.3% | 13.3% |
| Qwen3-14B-AWQ | 90.7% | 75.2% | 20.0% | 26.7% |
| Qwen3.8-27B IQ3 | 93.7% | 75.6% | 20.0% | 26.7% |

思考模式 AIME24（3.5-4B，`r_354b_*` 文件口径）：贪心 30.0% → 官方采样 16K 单次 20.0% / 32K 单次 36.7% / avg@4 27.5% / pass@4 40.0%；贪心失败 19 题重采样后合并 63.3%。
**勘误（2026-09-30）**：旧文"贪心 36.7% → 官方采样 70.0%"中 70.0 无法从任何存档结果复现（疑为笔误），36.7 实为 32K 采样单次成绩，勿再引用。
教训：**思考模型必须用采样参数**；官方"高分"口径是 avg@64 采样平均。

### 六.5 思考模式套件（2026-09-30 夜间，8 模型新增）

新下载 8 个数学向小模型（`code/arxiv/dl_math_suite.sh`，~53G）；评测协议：**思考 + 官方采样**（同上）、16K ctx、max_tokens 10-14K、avg@1（`code/eval/run_math_suite_think.sh`，结果 `~/bench/results/r_*_think.json`）。

| 模型 | CMATH | GSM8K | MATH250 | AMC83 | AIME22-24 | AIME24 | AIME25 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 (BF16) | 97.0 | 94.3 | 74.8 | 68.7 | 40.0 | **46.7** | **40.0** |
| R1-0528-Qwen3-8B (AWQ) | 98.3 | 92.0 | 61.6 | 42.2 | 24.4 | 30.0 | 16.7 |
| Qwen3.5-4B (BF16, 思考补测) | 94.0 | 79.7 | 68.0 | 42.2 | — | 20.0 | 20.0 |
| Skywork-OR1-Math-7B (GGUF Q4) | — | — | — | — | — | 26.7 | 26.7 |
| Polaris-4B-Preview (BF16) | — | — | — | — | — | 30.0 | — |
| Phi-4-reasoning-plus (AWQ) | — | — | — | — | — | 3.3 | — |

（同口径既有参考：Qwen3-14B 思考 AIME24=50.0、Qwen3.8-27B=43.3，见 `r_14b/r_3827_aime24_think.json`；Qwen3.5-4B 思考全套为 09-30 白天补测 `r_q354bt_*`，注意其思考模式 GSM8K 79.7 反而低于非思考 92.7——简单题过度思考+截断）

- 图表：`results/data_stats/20260930_scores_by_benchmark_colorblind_think.png`
- **16K ctx 是硬瓶颈**：长思维链模型（R1/Thinking-2507/Polaris/Phi-4R）大量截断，AIME 普遍只有官方口径（32-128K 预算）的 1/3~1/2；同口径（avg@1）本机思考最高是 Qwen3-14B 50.0（`r_14b_aime24_think.json`），新增的 Qwen3-4B-Thinking-2507 以 4B 之身拿到 46.7 居第二
- Phi-4-reasoning-plus 不可用：AIME17/30 顶满 token 上限（aime24=3.3）+ 14B-AWQ 仅 ~100 t/s（KV 余量小），16GB 卡装不下它的思考预算
- DeepScaleR-1.5B 成绩存疑未列：疑似模板缺 `<think>` 预填导致浅答（0/30，`r_dsr15_aime24_think.json`），待修模板重测
- OpenMath-Nemotron-14B / AceReason-1.1-7B（GGUF）已就位未测：夜间时间耗尽（llama.cpp 4 并发 ~96 t/s）
- 踩坑记录：hf-mirror 社区 AWQ 的 tokenizer 隐患（glenic 版 DeepSeek 词表错转换，修复=Qwen3 解码器+DeepSeek added_tokens 杂交，`models/r1-0528-qwen3-8b-awq/tok_backup_*`）；llama.cpp 需 `--reasoning-format none` 否则思考被拆进 reasoning_content、bench 判 0

### 六.6 完整矩阵：13 模型 × 7 benchmark × 2 协议（2026-10-19 全部实测，182/182）

国庆假期补全（`code/eval/fill_suite*.sh` 四级接力 + systemd 自愈 + `.partial` 断点续跑）。**交付图**：`results/data_stats/20261019_scores_greedy_13x7.png` / `20261019_scores_think_13x7.png`（`plot_scores_13x7_two_charts.py`；Science/AAAS 期刊配色，模型按各图 MATH-250 成绩降序排列，两图各自排序）。

**贪心（temp=0；AMC83/AIME22-24 为英文 `_en` 口径）**：

| 模型 | CMATH | GSM8K | MATH | AMC83 | AIME22-24 | AIME24 | AIME25 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (BF16) | 97.0 | 92.7 | 75.2 | 68.7 | 28.9 | 30.0 | 33.3 |
| Qwen3-4B (BF16) | 97.0 | 88.7 | 70.0 | 55.4 | 15.6 | 16.7 | 16.7 |
| Qwen3-8B (AWQ) | 97.7 | 91.0 | 71.6 | 53.0 | 12.2 | 23.3 | 13.3 |
| Qwen3-14B (AWQ) | 98.3 | 90.7 | 75.2 | 61.4 | 17.8 | 20.0 | 26.7 |
| Qwen3.8-27B (IQ3) | 97.3 | 93.7 | 75.6 | **72.3** | **37.8** | 13.3 | 20.0 |
| Qwen3.5-9B (NF4) | 97.7 | 92.3 | 72.8 | 67.5 | 26.7 | 30.0 | 23.3 |
| K2-Horizon-7B (NF4) | 87.0 | 73.0 | 69.6 | **73.5** | 28.9 | 30.0 | 20.0 |
| ChatGLM3-6B (NF4) | 67.7 | 50.7 | 14.0 | 4.8 | 0.0 | 0.0 | 0.0 |
| Thinking-2507 (BF16) | 95.3 | 82.0 | 52.8 | 20.5 | 0.0 | 6.7 | 6.7 |
| R1-0528-8B (AWQ) | 95.3 | 74.7 | 41.2 | 24.1 | 1.1 | 3.3 | 0.0 |
| Skywork-OR1-Math (Q4) | 94.3 | 78.7 | 49.2 | 14.5 | 2.2 | 6.7 | 6.7 |
| Polaris-4B (BF16) | 97.7 | 89.7 | 72.0 | 55.4 | 18.9 | 16.7 | 16.7 |
| Phi-4R-plus (AWQ) | 26.3 | 46.0 | 19.6 | 14.5 | 2.2 | 0.0 | 3.3 |

**思考/官方采样（temp=1.0, top_p=0.95, top_k=20, pp=1.5；16K ctx，avg@1）**：

| 模型 | CMATH | GSM8K | MATH | AMC83 | AIME22-24 | AIME24 | AIME25 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (BF16) | 94.0 | 79.7 | 68.0 | 42.2 | 16.7 | 20.0 | 20.0 |
| Qwen3-4B (BF16) | 97.0 | 93.3 | 73.2 | 72.3 | 50.0 | 56.7 | **56.7** |
| Qwen3-8B (AWQ) | 97.3 | **97.0** | 69.6 | 74.7 | 47.8 | 46.7 | 43.3 |
| Qwen3-14B (AWQ) | **98.3** | 95.7 | 72.4 | 77.1 | 50.0 | 50.0 | 50.0 |
| Qwen3.8-27B (IQ3) | 93.0 | 80.7 | **81.2** | **81.9** | **53.3** | 43.3 | 33.3 |
| Qwen3.5-9B (NF4) | 90.7 | 67.7 | 49.2 | 16.9 | 7.8 | 6.7 | 3.3 |
| K2-Horizon-7B (NF4) | 88.3 | 77.3 | 72.0 | **78.3** | 51.1 | **60.0** | 53.3 |
| ChatGLM3-6B (NF4) | 68.0 | 47.3 | 14.8 | 3.6 | 1.1 | 3.3 | 0.0 |
| Thinking-2507 (BF16) | 97.0 | 94.3 | **74.8** | 68.7 | 40.0 | 46.7 | 40.0 |
| R1-0528-8B (AWQ) | 98.3 | 92.0 | 61.6 | 42.2 | 24.4 | 30.0 | 16.7 |
| Skywork-OR1-Math (Q4) | 97.7 | 88.3 | 65.6 | 55.4 | 17.8 | 26.7 | 26.7 |
| Polaris-4B (BF16) | 97.3 | 92.3 | 66.4 | 55.4 | 25.6 | 30.0 | 16.7 |
| Phi-4R-plus (AWQ) | 92.7 | 83.0 | 48.4 | 22.9 | 6.7 | 3.3 | 3.3 |

注记与勘误：

- **思考模式支持情况（2024-09 o1 前后的分界）**——13 个模型分三类：①**真双模**（Qwen3 系 hybrid，官方可开关思考）：Qwen3.5-4B / Qwen3-4B / Qwen3-8B / Qwen3-14B / Qwen3.8-27B / Qwen3.5-9B，两图对它们是名副其实的两种模式；②**思考专精**（官方只有思考态，2025 年起 R1 时代产物）：Thinking-2507 / R1-0528-8B / Skywork-OR1 / Phi-4R，其**贪心列不构成能力读数**（用错解码方式）；③**无思考模式**：ChatGLM3-6B（2023-10 发布，早于 o1 约 1 年），其"思考"列实为采样+长预算，非思考能力。K2-Horizon / Polaris 为 2025-26 新世代（K2 官方定位即推理/智能体）。提示词本身含"一步步推理"（CoT 提示），故贪心列里所有模型也写解题步骤——与 o1 式 RL 思考链是两回事

- **推理路线**：27B 全程 llama.cpp 单 slot（4 slot 会 KV 溢出连环 500）；K2 / ChatGLM3 / Qwen3.5-9B 走 transformers NF4（`code/eval/bench_transformers_task.py`，支持 `--thinking/--sampling/--offset` 断点分块）；Skywork 为 GGUF Q4（llama.cpp）；其余 8 个 vLLM 0.28（16K ctx，fp8 KV）
- **勘误**：Qwen3.8-27B 贪心 AIME24/25 上表为 2026-10 重测值 13.3/20.0；9 月旧档的 80%/73% 系批量请求错误（vLLM 整批 per-item abort）所致，作废勿引
- **思考模型的贪心列普遍塌到 0 属预期**（坑6：贪心触发重复循环 + 小预算截断），不代表模型能力；两图对比请以各自协议解读
- **ChatGLM3-6B 双协议均最弱**（transformers 5.16.1 兼容层 + NF4 + 无原生思考模式），其 think 列仅"带思考格式提示的采样"
- **Qwen3.5-9B 思考 AMC83=16.9 异常低为实测值**（NF4 路线），与其贪心 67.5 反差大，疑量化+采样交互，未深究
- **glm（ChatGLM3）思考 max_new=6144**：更大预算在本机 vGPU 上反复触发整批 CUDA abort（错误率 84-88% 的"中毒文件"即由此来），6144 为实证稳定上限
- **AIME avg@1 波动**：同题集两次采样差距可达 13pp（Qwen3-4B AIME25 56.7→43.3）。方差样本（第二批 s2）：Qwen3-8B AIME24=60.0/AIME25=46.7、Qwen3-4B AIME24=56.7/AIME25=43.3、Thinking-2507 AIME24=50.0。**AIME 列 ±7pp 内的模型间差距应视为噪声**（后续实测校准为 ~10pp，见八）

### 六.7 事实性/知识基准（2026-10-26，8 模型 × 3 基准 + 填空对照）

明细：`results/data_stats/20261023_facts_matrix.md`（HTML：`docs/20261023_facts_note.html`；跑批与排障全过程：`docs/20261023_night_log.md`）。三个基准均为分层抽样：SimpleQA-EN 1500 题、Chinese-SimpleQA 1200 题、MMLU-Pro 1000 题；判分 strict=归一化精确匹配，loose=金标包含于回答。

- **英文事实精度全场覆没**：SimpleQA-EN strict 最高仅 3.4%（Qwen3-14B-AWQ），本地小模型与前沿差距巨大
- **语言偏科极端案例**：Qwen3.5-4B 中文 SimpleQA strict 28.2% 断层第一（14B 为 16.5%），英文仅 2.5%
- **再认 vs 回忆**：同批 MMLU-Pro 题去掉选项改填空（金标=正确选项文本），8 个模型全部下降 22.6–52.9pp——"选得对、写不出"；填空判分更严，差值只作模型间相对比较
- **判分器教训**（比数字更重要）：思考模型跑选择题若"取首个 A–J 字母"，会被推理文本污染（代词 "I" 也落在 A–J 内）→ 两模型 10.2% ≈ 十选项瞎猜基线；修复版 `code/eval/bench_facts2.py`（剥 `<think>` 块 > 标记词后字母 > 末字母 > 首字母）重测为 51.6% / 37.6%（表中 †）。分析脚本的 glob `r_*_s*.json` 匹配不到 `_csqa`，中文节静默缺失两天才发现。**任何异常低或异常一致的分数，先查判分器，再怪模型。**

## 七、环境要点

- Miniconda：`~/miniconda3`，环境 `vllm`（py3.12 + vLLM 0.28 + flashinfer 修复）、`sglang`（0.5.19）
- CUDA 编译工具：vllm 环境内置 nvcc 13.0；llama.cpp 编译脚本 `code/services/build_llamacpp.sh`（`GGML_CUDA_NO_VMM=ON`）
- conda/pip 源：清华；模型源：ModelScope（hf-mirror 不稳定）
- 数据集下载走 `hf-mirror.com/datasets/<repo>/resolve/main/<file>`，直连 curl

## 八、评测方法论：别被单次跑分骗了

给想认真做小规模评测的人。以下结论全部来自 `results/data_stats/20261022_*`（自动生成，脚本在 `code/eval/`），完整叙述见 `docs/20261022_aime_variance_note.html`。它们与 MathArena 每题跑 4 次取平均、近年评测统计学文献的结论一致——这里的价值是**可复现、带代码、带原始数据**。

1. **同题多采样，报 avg@k 而不是单次。** 同一模型同一题集，思考模式下两次采样可差 13pp；13 个 k≥2 组合的单次极差中位数 **10.0pp**（`20261022_night_var_matrix.md`）。**10pp 内的差距不下排名结论**（六.6 的"±7pp"是早期经验值，偏保守）。
2. **两两比较要过 bootstrap。** 题目级重采样 10000 次，差值的 95% 区间不含 0 才算可信（`20261022_significance.md`）。AIME24 上 K2-Horizon-7B 比 Qwen3-14B 高 6.7pp，区间 [-2.8, +15.8]——噪声；合并 24+25 两卷 60 题能提高分辨率，但 Qwen3-14B vs Qwen3-4B 仍不可分（+2.9，[-2.6, +8.6]）。
3. **看题目级翻转率。** 同一题 k 次采样既对又错 = "掷硬币题"。AIME24 上 Qwen3-4B 翻转率 40%、AIME25 上 37%（`20261022_item_stability.md`）；翻转集中在少数边界难度题，对错由思维链走到哪条岔路决定。模型间差距小于翻转率时，排名无意义。
4. **截断要先排除。** 长思维链模型在 16K ctx 下大量顶满预算，AIME 只有官方口径（32–128K）的 1/3~1/2；`20261022_truncation.md` 用"错而长率"区分"不会做"与"没写完"。
5. **思考模型的贪心列不是能力读数。** 贪心触发重复循环 + 小预算截断，普遍塌到 0（坑 6）；思考专精模型的"贪心"列应整列忽略。
6. **怀疑判分器。** 见六.7 的两个教训：选择题用抗污染字母提取（`bench_facts2.py`），简答题同时报 strict/loose；换模型后分数"异常低"或"异常一致"，先验判分器。

复现工具（全部路径无关或支持环境变量）：`code/eval/bench.py`（API 路线评测）→ `code/data/prep_avg4.py agg`（avg@k / pass@k）→ `analyze_night_var.py`（多采样聚合 + 方差）→ `plot_night_forest.py`（bootstrap CI + 两两显著性，读仓库内 `20261022_night_pooled.json`，离线可复现）→ `analyze_item_stability.py`（翻转率）→ `analyze_truncation.py`（截断）。

## 九、路径约定与可复用脚本

- **两侧布局**：推理在 WSL 内跑（用户 `ubuntu`，家目录 `/home/ubuntu`）；分析/画图在 Windows 侧跑，通过 UNC 路径 `//wsl.localhost/Ubuntu/home/ubuntu/...` 读 WSL 文件。**脚本里的 `/home/ubuntu` 就是 WSL 的 `$HOME`**，换机器时按你的发行版名/用户名替换。
- **目录**：`~/bench/raw/`（原始数据集，`code/data/dl_*.sh` 下载）→ `~/bench/tasks/`（任务 jsonl，`prep_*.py` 生成）→ `~/bench/results/`（`r_<模型tag>_<任务>[_think[_s<k>]].json`）；模型在 `~/models/`；Python 环境在 `~/miniconda3/envs/vllm`。
- **两个环境变量**，默认值即本机布局，不设就是原行为：
  - `BENCH_HOME`（默认 `/home/ubuntu/bench`）：数据下载、`prep_*` 任务文件生成的根目录
  - `BENCH_RESULTS`（默认 `//wsl.localhost/Ubuntu/home/ubuntu/bench/results`）：`analyze_*.py` / `plot_exp_counts.py` / `plot_aime83_24.py` 读结果的目录；分析你自己的结果时指向它即可，输出仍写回仓库 `results/data_stats/`。模型 tag 需在脚本顶部 `NAMES` 字典登记。
- **可直接复用**（路径全由参数传入）：`code/eval/bench.py`（OpenAI 兼容 API 数学评测）、`bench_facts.py` / `bench_facts2.py`（事实性基准，后者为抗污染字母提取版）、`gvr_probe.py`（N 采样 + 自验证探针）、`bench_transformers_task.py`（transformers 直跑，支持 `--offset` 断点分块）、`plot_night_forest.py`、`analyze_item_stability.py`。
- **个人运行记录**（含本机绝对路径与环境变量，按需修改再用）：`code/eval/run_*.sh`、`fill_*.sh`、`night*.sh`、`redo_*.sh`，`code/services/*.service` 与 `build_llamacpp.sh`；`code/arxiv/` 为一次性实验脚本存档，`results/arxiv/` 为杂散临时文件。
- **换行符**：`.gitattributes` 强制 `*.sh` / `*.service` / `*.py` 为 LF——Windows 侧 `core.autocrlf=true` 会把 CRLF 写进工作区，bash 与 systemd 都会因此报错。

## 许可

代码与文档以 [MIT](LICENSE) 发布。模型权重与数据集不入库，各自遵循其原始许可（数据集来源与致谢见 `docs/20260928_dataset_credits_note.html`）。
