# NUMA 与 pinned H2D 校准 · 20261210T165308Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `config.json` | NUMA 校准的 GPU、节点与 CPU 配置。 | [config.json](config.json) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `topology.txt` | GPU/CPU/NUMA 拓扑观测。 | [topology.txt](topology.txt) |
| `2-local.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [2-local.json](2-local.json) |
| `3-local.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [3-local.json](3-local.json) |
| `1-remote.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [1-remote.json](1-remote.json) |
| `4-remote.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [4-remote.json](4-remote.json) |
| `0-unbound.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [0-unbound.json](0-unbound.json) |
| `5-unbound.json` | JSON 记录，顶层字段为 `label`、`allowed_cpus`、`gpu`、`torch`、`rows`。 | [5-unbound.json](5-unbound.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [0-unbound.log](0-unbound.log) |
