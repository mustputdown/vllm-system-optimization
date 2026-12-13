# Decode 时间线与设备校准 · 20261209T171645Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `prompt.json` | 受控 decode 使用的源请求 ID 和 token 序列。 | [prompt.json](prompt.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `warmup.json` | 预热请求执行记录，预热独立于正式性能统计。 | [warmup.json](warmup.json) |
| `gpu-after.txt` | 退出清理后的 GPU 状态。 | [gpu-after.txt](gpu-after.txt) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `calibration.json` | 设备复制与代表性 GEMM 的校准计时。 | [calibration.json](calibration.json) |
| `model-config.json` | 用于计算矩阵规模、权重流量等估计的模型结构。 | [model-config.json](model-config.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](server-command.json) |
| `profile-batch-1_rep-1.json` | JSON 记录，顶层字段为 `batch`、`input_tokens`、`output_tokens_per_request`、`profile`、`duration_s`、`output_token_throughput`、`requests`、`capture_window`、`pure_decode_capture`、`preemptions`。 | [profile-batch-1_rep-1.json](profile-batch-1_rep-1.json) |
| `profile-batch-32_rep-1.json` | JSON 记录，顶层字段为 `batch`、`input_tokens`、`output_tokens_per_request`、`profile`、`duration_s`、`output_token_throughput`、`requests`、`capture_window`、`pure_decode_capture`、`preemptions`。 | [profile-batch-32_rep-1.json](profile-batch-32_rep-1.json) |
| `profile-batch-128_rep-1.json` | JSON 记录，顶层字段为 `batch`、`input_tokens`、`output_tokens_per_request`、`profile`、`duration_s`、`output_token_throughput`、`requests`、`capture_window`、`pure_decode_capture`、`preemptions`。 | [profile-batch-128_rep-1.json](profile-batch-128_rep-1.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [calibration.log](calibration.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [performance-batch-128_rep-1.after.prom](performance-batch-128_rep-1.after.prom) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
| `*.trace.json.gz` | 压缩的原始 CPU/CUDA trace，可解压后检查事件。 | [4090_2269646.1796836743257942963.pt.trace.json.gz](traces/batch-1/4090_2269646.1796836743257942963.pt.trace.json.gz) |
| `performance-*.json` | 独立无 profiler 性能轮次；按文件名识别 batch 或重复编号。 | [performance-batch-128_rep-1.json](performance-batch-128_rep-1.json) |
