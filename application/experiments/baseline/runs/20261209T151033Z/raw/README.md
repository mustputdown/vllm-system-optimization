# 初始服务基线 · 20261209T151033Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `kernel.txt` | 操作系统及内核版本。 | [kernel.txt](kernel.txt) |
| `gpu-after.txt` | 退出清理后的 GPU 状态。 | [gpu-after.txt](gpu-after.txt) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `environment.txt` | 本次 GPU、端口、模型、数据路径、启动时间及 Python/vLLM 版本。 | [environment.txt](environment.txt) |
| `model-sha256.txt` | 模型各分片的 SHA256，确认测量时使用的权重文件。 | [model-sha256.txt](model-sha256.txt) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](gpu-telemetry.jsonl) |
| `dataset_manifest.json` | 本次使用的公共数据选择规则、版本和 hash。 | [dataset_manifest.json](dataset_manifest.json) |
| `measured-requests.json` | baseline 每轮预期的 100 条请求 ID、长度及总 token 工作量。 | [measured-requests.json](measured-requests.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [rate-1_rep-1.log](rate-1_rep-1.log) |
| `*.gpu-after.csv` | 这一轮请求结束后的 GPU 时间戳、显存和利用率。 | [rate-1_rep-1.gpu-after.csv](rate-1_rep-1.gpu-after.csv) |
| `*.gpu-before.csv` | 这一轮请求开始前的 GPU 时间戳、显存和利用率。 | [rate-1_rep-1.gpu-before.csv](rate-1_rep-1.gpu-before.csv) |
| `rate-*_rep-*.json` | CLI 压测原始结果。文件名表示到达率和重复轮次，保存完成数、工作量、吞吐和逐请求长度/延迟数组；同名 log 为执行日志。 | [rate-1_rep-1.json](rate-1_rep-1.json) |

## 压测 JSON 的主要字段

以 rate-2_rep-3.json 为例，表示设定到达率 2 req/s 的第三轮测量。九个窗口使用相同的 100 条预期请求。

| 字段 | 含义与单位 |
|---|---|
| request_rate、num_prompts | 设定到达率（req/s）与本轮请求数 |
| completed、errors | 完成请求数，以及与逐请求数组位置对应的错误信息 |
| duration | 本轮计时长度，单位秒，包含最后请求排空 |
| total_input_tokens、total_output_tokens | 实际输入、输出 token 总量 |
| request_throughput、output_throughput | 实测请求吞吐（req/s）和输出吞吐（token/s） |
| input_lens、output_lens | 每条请求的输入、输出 token 数，按相同数组索引对应 |
| ttfts | 每条请求的首 token 延迟，单位秒 |
| itls | 每条请求内部相邻输出 token 的间隔列表，单位秒 |
| generated_texts | 每条请求的模型生成文本 |
| mean_*_ms、p50_*_ms、p95_*_ms、p99_*_ms | 汇总延迟，单位毫秒；ttft 为首 token 延迟，tpot 为每输出 token 时间，e2el 为请求总延迟 |

measured-requests.json 保存预期 ID 和长度；validate.py 检查本轮完成数及总工作量。检查结果、逐轮统计与聚合图保存在同次运行的 analysis/，见对应分析数据说明。

