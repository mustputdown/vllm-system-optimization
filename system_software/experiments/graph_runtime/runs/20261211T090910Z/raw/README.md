# 图执行运行时诊断 · 20261211T090910Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `phase.json` | JSON 记录，顶层字段为 `pairdot`、`bf16_tuned`、`full_graph_requested`。 | [phase.json](baseline/phase.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `steps.jsonl` | 执行器真实矩阵形状、步骤和 CPU/GPU 边界标记。 | [steps.jsonl](baseline/steps.jsonl) |
| `command.json` | 实际启动该探测或验证的命令。 | [command.json](baseline/command.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `reference.json` | 显式引用的前置数据及复用范围。 | [reference.json](reference.json) |
| `workloads.json` | 本次使用的完整冻结请求，包含 token IDs、输出长度和到达时刻。 | [workloads.json](workloads.json) |
| `allocator.jsonl` | 诊断步骤中的缓存分配器计数或状态增量。 | [allocator.jsonl](baseline/allocator.jsonl) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](baseline/gpu-telemetry.jsonl) |
| `source-manifest.json` | 本次运行附带的配置、来源或工具记录。 | [source-manifest.json](instrumentation/source-manifest.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [server.log](baseline/server.log) |
| `*.txt` | 环境、配置、采集边界或工具输出的文本记录；具体用途由文件名及内容确定。 | [control.txt](baseline/control.txt) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
| `*requests.json` | 本次冻结请求、采集窗口请求或预期工作量。结合文件名及请求字段区分预期输入和实际执行记录。 | [census-requests.json](baseline/census-requests.json) |
| `*.trace.json.gz` | 压缩的原始 CPU/CUDA trace，可解压后检查事件。 | [4090_3919377.1796980337203892165.pt.trace.json.gz](full_baseline/cpu-traces/4090_3919377.1796980337203892165.pt.trace.json.gz) |
