# 跨层共享数据

| 位置 | 使用范围与来源 |
|---|---|
| raw/ShareGPT_V3_unfiltered_cleaned_split.json | 本地原始语料，数据准备和独立请求选择使用 |
| [raw/gsm8k_test.jsonl](raw/gsm8k_test.jsonl) | 随项目提供的 1319 题 GSM8K test，多实验共享的质量任务，也供独立结果审计使用 |
| [prepared/sharegpt/](prepared/sharegpt/) | prepare_sharegpt.py 生成的 512 条首轮配对、长度、基础 100 条请求与来源清单，三层均有消费者 |
| [workloads/runtime_policies/](workloads/runtime_policies/) | 调度、NUMA 与逐通道 FP8 服务共同使用的三组压力输入，bf16_matrix 准备脚本也从中提取负载 |
| [workloads/bf16_service/](workloads/bf16_service/) | 初版融合、动态修正、pairdot、图模式四个服务实验共享的完全相同冻结输入；矩阵覆盖和图诊断也读取它 |
| [calibration/bf16_cublaslt/](calibration/bf16_cublaslt/) | bf16_gemm/autotune.py 筛选的受约束算法表，跨层的筛选、源码构建和服务执行读取 |

准备公共 ShareGPT 输入的入口为 [prepare_sharegpt.py](prepare_sharegpt.py)，需要本地语料和模型 tokenizer。共享输入按实际使用实验的最近共同父目录放置；单实验输入位于该实验 data/，仅应用层实验共享的输入位于 application/experiments/data/。

workloads.json 固定 token IDs、输出长度和到达时刻；workload-manifest.json 说明来源与总工作量。运行目录内的冻结副本用于确认那次测量实际使用的版本。
