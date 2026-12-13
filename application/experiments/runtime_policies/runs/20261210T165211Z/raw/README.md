# 多负载调度与页表服务对照 · 20261210T165211Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `baseline_before/` | `{"budget": 2048}` |
| `dirty_rows/` | `{"budget": 2048, "dirty": true}` |
| `static_512/` | `{"budget": 512}` |
| `static_4096/` | `{"budget": 4096}` |
| `adaptive/` | `{"budget": 4096, "adaptive": true}` |
| `baseline_after/` | `{"budget": 2048}` |

本次有失败/中断记录：`{'error': 'KeyboardInterrupt()'}`。已有文件只覆盖实际完成部分。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `failure.json` | 中断或异常原因；结合已写出的请求文件确定实际完成范围。 | [failure.json](failure.json) |
| `topology.txt` | GPU/CPU/NUMA 拓扑观测。 | [topology.txt](topology.txt) |
| `excluded.json` | 整轮排除的具体原因。 | [excluded.json](excluded.json) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `workloads.json` | 本次使用的完整冻结请求，包含 token IDs、输出长度和到达时刻。 | [workloads.json](workloads.json) |
| `unit-results.json` | 固定 seed 的差分/状态检查及局部计时。 | [unit-results.json](adaptive_scheduler/unit-results.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](baseline_before/gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](baseline_before/server-command.json) |
| `source-manifest.json` | JSON 记录，顶层字段为 `vllm`、`source`、`baseline_sha256`、`patched_sha256`。 | [source-manifest.json](source_block_table/source-manifest.json) |
| `scheduler-steps.jsonl` | 调度步骤预算、prefill/decode token 量及执行耗时。 | [scheduler-steps.jsonl](baseline_before/scheduler-steps.jsonl) |
| `workload-manifest.json` | 输入来源、选择规则、seed、请求数与 token 工作量。 | [workload-manifest.json](workload-manifest.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [server.log](baseline_before/server.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [decode64-rep1.after.prom](baseline_before/decode64-rep1.after.prom) |
| `*-rep*.json` | 固定工作量客户端结果。保存 requests、usage、文本及其 hash、窗口时间、吞吐和延迟统计；文件名表示负载和重复轮次。 | [decode64-rep1.json](baseline_before/decode64-rep1.json) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
