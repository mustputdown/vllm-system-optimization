# 真实权重 BF16 矩阵筛选 · 20261210T185252Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `command.json` | 实际启动该探测或验证的命令。 | [command.json](baseline/command.json) |
| `profile.json` | JSON 记录，顶层字段为 `batch`、`input_tokens`、`output_tokens_per_request`、`profile`、`duration_s`、`output_token_throughput`、`requests`、`capture_window`、`pure_decode_capture`。 | [profile.json](baseline/profile.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [server.log](baseline/server.log) |
| `*.trace.json.gz` | 压缩的原始 CPU/CUDA trace，可解压后检查事件。 | [4090_3440769.1796928854081831792.pt.trace.json.gz](baseline/traces/4090_3440769.1796928854081831792.pt.trace.json.gz) |
| `performance-*.json` | 独立无 profiler 性能轮次；按文件名识别 batch 或重复编号。 | [performance-1.json](baseline/performance-1.json) |
