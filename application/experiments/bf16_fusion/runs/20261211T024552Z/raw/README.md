# 初版投影与激活融合服务验证 · 20261211T024552Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `baseline_before/` | `{"budget": 2048, "quality": true}` |
| `bf16_fusion/` | `{"budget": 2048, "bf16_fusion": true, "repeats": 3, "quality": true}` |
| `baseline_after/` | `{"budget": 2048, "quality": true}` |

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `gsm8k.json` | 完整质量任务的逐题输出、正确性、格式/截断信息及汇总。 | [gsm8k.json](baseline_after/gsm8k.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `topology.txt` | GPU/CPU/NUMA 拓扑观测。 | [topology.txt](topology.txt) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `ablation.json` | JSON 记录，顶层字段为 `path`。 | [ablation.json](ablation.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `workloads.json` | 本次使用的完整冻结请求，包含 token IDs、输出长度和到达时刻。 | [workloads.json](workloads.json) |
| `unit-results.json` | 固定 seed 的差分/状态检查及局部计时。 | [unit-results.json](adaptive_scheduler/unit-results.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](baseline_after/gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](baseline_after/server-command.json) |
| `sched_schedstats.txt` | 采集时内核调度统计开关；关闭时不能把等待计数的零值解释为无等待。 | [sched_schedstats.txt](sched_schedstats.txt) |
| `source-manifest.json` | JSON 记录，顶层字段为 `source`、`version`、`baseline_sha256`、`patched_sha256`、`supported`、`fused_m`、`config`。 | [source-manifest.json](source_bf16_fusion/source-manifest.json) |
| `scheduler-steps.jsonl` | 调度步骤预算、prefill/decode token 量及执行耗时。 | [scheduler-steps.jsonl](baseline_after/scheduler-steps.jsonl) |
| `dynamic-followup.json` | JSON 记录，顶层字段为 `path`、`historical_reference`、`change`。 | [dynamic-followup.json](dynamic-followup.json) |
| `process-topology.json` | 本次运行附带的配置、来源或工具记录。 | [process-topology.json](baseline_after/process-topology.json) |
| `workload-manifest.json` | 输入来源、选择规则、seed、请求数与 token 工作量。 | [workload-manifest.json](workload-manifest.json) |
| `dynamic-launch-retry.json` | JSON 记录，顶层字段为 `initial`、`error`、`retry`、`system_configuration_changed`。 | [dynamic-launch-retry.json](dynamic-launch-retry.json) |
| `balanced-unit-results.json` | 第二版控制器的边界检查记录。 | [balanced-unit-results.json](adaptive_scheduler/balanced-unit-results.json) |
| `baseline-activation-provenance.json` | 基线服务实际编译激活的代码片段与来源。 | [baseline-activation-provenance.json](baseline-activation-provenance.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [quality.log](baseline_after/quality.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [decode1-rep1.after.prom](baseline_after/decode1-rep1.after.prom) |
| `*.ttir` | Triton 编译中间表示，用于计算/类型及动态参数检查。 | [representative-activation.ttir](representative-activation.ttir) |
| `*-rep*.json` | 固定工作量客户端结果。保存 requests、usage、文本及其 hash、窗口时间、吞吐和延迟统计；文件名表示负载和重复轮次。 | [decode1-rep1.json](baseline_after/decode1-rep1.json) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
