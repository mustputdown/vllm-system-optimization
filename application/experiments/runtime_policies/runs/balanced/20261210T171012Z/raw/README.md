# 多负载调度与页表服务对照 · 20261210T171012Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `adaptive_balanced/` | `{"budget": 4096, "adaptive": true, "scheduler_cls": "application.experiments.adaptive_scheduler.balanced.BalancedScheduler"}` |
| `baseline_after/` | `{"budget": 2048}` |

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `topology.txt` | GPU/CPU/NUMA 拓扑观测。 | [topology.txt](topology.txt) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `reference.json` | 显式引用的前置数据及复用范围。 | [reference.json](reference.json) |
| `workloads.json` | 本次使用的完整冻结请求，包含 token IDs、输出长度和到达时刻。 | [workloads.json](workloads.json) |
| `unit-results.json` | 固定 seed 的差分/状态检查及局部计时。 | [unit-results.json](adaptive_scheduler/unit-results.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](adaptive_balanced/gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](adaptive_balanced/server-command.json) |
| `source-manifest.json` | JSON 记录，顶层字段为 `vllm`、`source`、`baseline_sha256`、`patched_sha256`。 | [source-manifest.json](source_block_table/source-manifest.json) |
| `scheduler-steps.jsonl` | 调度步骤预算、prefill/decode token 量及执行耗时。 | [scheduler-steps.jsonl](adaptive_balanced/scheduler-steps.jsonl) |
| `workload-manifest.json` | 输入来源、选择规则、seed、请求数与 token 工作量。 | [workload-manifest.json](workload-manifest.json) |
| `balanced-unit-results.json` | 第二版控制器的边界检查记录。 | [balanced-unit-results.json](adaptive_scheduler/balanced-unit-results.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [server.log](adaptive_balanced/server.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [decode64-rep1.after.prom](adaptive_balanced/decode64-rep1.after.prom) |
| `*-rep*.json` | 固定工作量客户端结果。保存 requests、usage、文本及其 hash、窗口时间、吞吐和延迟统计；文件名表示负载和重复轮次。 | [decode64-rep1.json](adaptive_balanced/decode64-rep1.json) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
