# 多负载调度与页表服务对照 · 20261210T172016Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

## 测量阶段

| 阶段目录 | 条件 |
|---|---|
| `baseline/` | `{"budget": 2048}` |
| `dirty_rows/` | `{"budget": 2048, "dirty": true}` |
| `adaptive_balanced/` | `{"budget": 4096, "adaptive": true, "scheduler_cls": "application.experiments.adaptive_scheduler.balanced.BalancedScheduler"}` |

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `plan.json` | 本次使用的阶段与固定配置。 | [plan.json](plan.json) |
| `gsm8k.json` | 完整质量任务的逐题输出、正确性、格式/截断信息及汇总。 | [gsm8k.json](adaptive_balanced/gsm8k.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `command.json` | 实际启动该探测或验证的命令。 | [command.json](adaptive_balanced/command.json) |
| `scheduler-steps.jsonl` | 调度步骤预算、prefill/decode token 量及执行耗时。 | [scheduler-steps.jsonl](adaptive_balanced/scheduler-steps.jsonl) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [quality.log](adaptive_balanced/quality.log) |
