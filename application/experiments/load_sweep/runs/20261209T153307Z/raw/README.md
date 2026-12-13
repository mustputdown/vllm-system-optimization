# 负载拐点扫描 · 20261209T153307Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `kernel.txt` | 操作系统及内核版本。 | [kernel.txt](kernel.txt) |
| `gpu-after.txt` | 退出清理后的 GPU 状态。 | [gpu-after.txt](gpu-after.txt) |
| `manifest.json` | JSON 记录，顶层字段为 `seed`、`raw_count`、`valid_first_pair_count`、`selected_count`、`raw_sha256`、`dataset_sha256`、`tokenizer_sha256`、`input_tokens`、`reference_output_tokens`。 | [manifest.json](manifest.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `model-config.json` | 用于计算矩阵规模、权重流量等估计的模型结构。 | [model-config.json](model-config.json) |
| `search-result.json` | 搜索停止时的区间与状态。 | [search-result.json](search-result.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](server-command.json) |
| `search-progress.json` | 负载扫描已完成的各档和重复轮次。 | [search-progress.json](search-progress.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [rate-12_rep-1.log](rate-12_rep-1.log) |
| `*.txt` | 环境、配置、采集边界或工具输出的文本记录；具体用途由文件名及内容确定。 | [vllm-0.10.1-scheduler-excerpt.txt](vllm-0.10.1-scheduler-excerpt.txt) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
| `*.command.json` | 对应测量窗口的客户端命令。 | [rate-12_rep-1.command.json](rate-12_rep-1.command.json) |
| `*requests.json` | 本次冻结请求、采集窗口请求或预期工作量。结合文件名及请求字段区分预期输入和实际执行记录。 | [requests.json](requests.json) |
| `*.metrics.jsonl` | 服务指标及进程的时间序列采样。 | [rate-12_rep-1.metrics.jsonl](rate-12_rep-1.metrics.jsonl) |
| `rate-*_rep-*.json` | CLI 压测原始结果。文件名表示到达率和重复轮次，保存完成数、工作量、吞吐和逐请求长度/延迟数组；同名 log 为执行日志。 | [rate-12_rep-1.json](rate-12_rep-1.json) |
