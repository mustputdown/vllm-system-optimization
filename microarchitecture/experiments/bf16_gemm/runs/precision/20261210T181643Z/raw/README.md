# 真实权重 BF16 矩阵筛选 · 20261210T181643Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `kind` | 矩阵角色，例如 up 上投影或 down 下投影。 |
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `reduced_precision_allowed` | 该行的 reduced_precision_allowed 条件或测量值，与该文件的配置和同列其他行对照。 |
| `backend` | 实际数学库后端。 |
| `layout` | 原生或转置存储布局。 |
| `nrmse_fp32` | 该行的 nrmse_fp32 条件或测量值，与该文件的配置和同列其他行对照。 |
| `max_abs` | 该行的 max_abs 条件或测量值，与该文件的配置和同列其他行对照。 |

