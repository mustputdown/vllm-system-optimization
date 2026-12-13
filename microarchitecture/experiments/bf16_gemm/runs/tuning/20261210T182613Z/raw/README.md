# 真实权重 BF16 矩阵筛选 · 20261210T182613Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `tuning.json` | 离线筛选的算法表，包含适用环境与选中条目；可被后续实验冻结使用。 | [tuning.json](tuning.json) |
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `kind` | 矩阵角色，例如 up 上投影或 down 下投影。 |
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `n` | 输出维度 N。 |
| `k` | 归约维度 K。 |
| `baseline_nrmse_fp32` | 基线相对 FP32 参考的误差。 |
| `options` | 候选算法、workspace、归约属性、误差和初筛耗时。 |
| `chosen` | 该行的 chosen 条件或测量值，与该文件的配置和同列其他行对照。 |
| `baseline_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `selected_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `paired_speedups` | 基线与候选耗时之比，大于 1 表示候选更快。 |
| `accepted` | 该行的 accepted 条件或测量值，与该文件的配置和同列其他行对照。 |

