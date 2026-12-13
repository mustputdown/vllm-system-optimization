# 库算法与 pairdot 消融 · 20261211T071724Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `baseline_before/` | `{"reference_only": true, "source_phase": "baseline_before"}` |
| `lt_only/` | `{"reference_only": true, "source_phase": "lt_only"}` |
| `pairdot_only/` | `{"reference_only": true, "source_phase": "pairdot_only"}` |
| `combined/` | `{"budget": 2048, "pairdot": true, "bf16_tuned": true, "repeats": 3, "quality": true}` |
| `baseline_after/` | `{"budget": 2048, "quality": true}` |

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `cpu.txt` | CPU 型号、拓扑等 lscpu 输出。 | [cpu.txt](cpu.txt) |
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `gsm8k.json` | 完整质量任务的逐题输出、正确性、格式/截断信息及汇总。 | [gsm8k.json](baseline_after/gsm8k.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `tuning.json` | 离线筛选的算法表，包含适用环境与选中条目；可被后续实验冻结使用。 | [tuning.json](bf16_cublaslt/tuning.json) |
| `holdout.json` | 关联的独立请求验证运行及是否为新测量。 | [holdout.json](holdout.json) |
| `routing.json` | pairdot 的冻结形状路由表及开发来源。 | [routing.json](source_bf16_pairdot/routing.json) |
| `topology.txt` | GPU/CPU/NUMA 拓扑观测。 | [topology.txt](topology.txt) |
| `progress.json` | 已完成窗口的指标记录；仅有 progress 仍可能属于部分运行。 | [progress.json](progress.json) |
| `gpu-before.txt` | 启动前的完整 GPU 状态与配置。 | [gpu-before.txt](gpu-before.txt) |
| `pip-freeze.txt` | 本次 Python 依赖版本清单。 | [pip-freeze.txt](pip-freeze.txt) |
| `reference.json` | 显式引用的前置数据及复用范围。 | [reference.json](reference.json) |
| `workloads.json` | 本次使用的完整冻结请求，包含 token IDs、输出长度和到达时刻。 | [workloads.json](workloads.json) |
| `unit-results.json` | 固定 seed 的差分/状态检查及局部计时。 | [unit-results.json](adaptive_scheduler/unit-results.json) |
| `holdout-retry.json` | 独立请求验证重试的来源和原因。 | [holdout-retry.json](holdout-retry.json) |
| `study-context.json` | 本次关联的诊断、筛选、验证路径。 | [study-context.json](study-context.json) |
| `gpu-telemetry.jsonl` | 带时间戳的 GPU 状态采样，包含利用率、显存和所观测进程信息。 | [gpu-telemetry.jsonl](baseline_after/gpu-telemetry.jsonl) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](baseline_after/server-command.json) |
| `sched_schedstats.txt` | 采集时内核调度统计开关；关闭时不能把等待计数的零值解释为无等待。 | [sched_schedstats.txt](sched_schedstats.txt) |
| `source-manifest.json` | JSON 记录，顶层字段为 `source`、`version`、`tuning_sha256`、`baseline_sha256`、`patched_sha256`。 | [source-manifest.json](source_bf16_gemm/source-manifest.json) |
| `scheduler-steps.jsonl` | 调度步骤预算、prefill/decode token 量及执行耗时。 | [scheduler-steps.jsonl](baseline_after/scheduler-steps.jsonl) |
| `process-topology.json` | 本次运行附带的配置、来源或工具记录。 | [process-topology.json](baseline_after/process-topology.json) |
| `workload-manifest.json` | 输入来源、选择规则、seed、请求数与 token 工作量。 | [workload-manifest.json](workload-manifest.json) |
| `balanced-unit-results.json` | 第二版控制器的边界检查记录。 | [balanced-unit-results.json](adaptive_scheduler/balanced-unit-results.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [quality.log](baseline_after/quality.log) |
| `*.prom` | 测量窗口前后完整 Prometheus 指标；计数器差值按窗口解释。 | [decode1-rep1.after.prom](baseline_after/decode1-rep1.after.prom) |
| `*-rep*.json` | 固定工作量客户端结果。保存 requests、usage、文本及其 hash、窗口时间、吞吐和延迟统计；文件名表示负载和重复轮次。 | [decode1-rep1.json](baseline_after/decode1-rep1.json) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |
