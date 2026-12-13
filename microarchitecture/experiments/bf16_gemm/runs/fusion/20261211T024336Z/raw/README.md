# 真实权重 BF16 矩阵筛选 · 20261211T024336Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |
| `environment.*` | GPU、软件、模型、端口及输入来源等本次环境记录。 | [environment.json](environment.json) |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `baseline_nrmse` | 该行的 baseline_nrmse 条件或测量值，与该文件的配置和同列其他行对照。 |
| `configs` | 该行的 configs 条件或测量值，与该文件的配置和同列其他行对照。 |
| `selected` | 通过筛选并冻结的候选配置。 |
| `paired_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `lt_shape_hit` | 该行的 lt_shape_hit 条件或测量值，与该文件的配置和同列其他行对照。 |
| `speedup_vs_original` | 基线与候选耗时之比，大于 1 表示候选更快。 |
| `speedup_vs_lt_separate` | 基线与候选耗时之比，大于 1 表示候选更快。 |

