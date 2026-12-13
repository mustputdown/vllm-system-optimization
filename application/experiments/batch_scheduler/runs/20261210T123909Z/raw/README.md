# 固定调度预算对照 · 20261210T123909Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `baseline_before/` | `{"gpu_memory_utilization": 0.9, "max_num_batched_tokens": 2048, "rates": [16], "repeats": 2}` |
| `tokens_1024/` | `{"gpu_memory_utilization": 0.9, "max_num_batched_tokens": 1024, "rates": [16], "repeats": 2}` |
| `tokens_4096/` | `{"gpu_memory_utilization": 0.9, "max_num_batched_tokens": 4096, "rates": [16], "repeats": 2}` |
| `baseline_after/` | `{"gpu_memory_utilization": 0.9, "max_num_batched_tokens": 2048, "rates": [16], "repeats": 2}` |

本次有失败/中断记录：`{'type': 'RuntimeError', 'message': 'Server exited during startup'}`。已有文件只覆盖实际完成部分。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `kernel.txt` | 操作系统及内核版本。 | [kernel.txt](kernel.txt) |
| `failure.json` | 中断或异常原因；结合已写出的请求文件确定实际完成范围。 | [failure.json](failure.json) |
| `gpu-after.txt` | 退出清理后的 GPU 状态。 | [gpu-after.txt](gpu-after.txt) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `model-config.json` | 用于计算矩阵规模、权重流量等估计的模型结构。 | [model-config.json](model-config.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](baseline_before/gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](baseline_before/server-command.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [rate-16_rep-1.log](baseline_before/rate-16_rep-1.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [rate-16_rep-1.after.prom](baseline_before/rate-16_rep-1.after.prom) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
| `*.command.json` | 对应测量窗口的客户端命令。 | [rate-16_rep-1.command.json](baseline_before/rate-16_rep-1.command.json) |
| `*requests.json` | 本次冻结请求、采集窗口请求或预期工作量。结合文件名及请求字段区分预期输入和实际执行记录。 | [requests.json](requests.json) |
| `*.metrics.jsonl` | 服务指标及进程的时间序列采样。 | [rate-16_rep-1.metrics.jsonl](baseline_before/rate-16_rep-1.metrics.jsonl) |
| `rate-*_rep-*.json` | CLI 压测原始结果。文件名表示到达率和重复轮次，保存完成数、工作量、吞吐和逐请求长度/延迟数组；同名 log 为执行日志。 | [rate-16_rep-1.json](baseline_before/rate-16_rep-1.json) |
