# 真实权重 BF16 矩阵筛选 · 20261210T181309Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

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
| `kind` | 矩阵角色，例如 up 上投影或 down 下投影。 |
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `k` | 归约维度 K。 |
| `n` | 输出维度 N。 |
| `backend` | 实际数学库后端。 |
| `layout` | 原生或转置存储布局。 |
| `weight_count` | 轮换使用的权重份数。 |
| `working_set_bytes` | 权重工作集大小，单位 byte。 |
| `median_ms` | 重复计时的中位耗时，单位 ms。 |
| `min_ms` | 记录中的最小耗时，单位 ms。 |
| `max_ms` | 记录中的最大耗时，单位 ms。 |
| `equal_fraction` | 与基线逐元素相等的比例。 |
| `max_abs_error` | 相对基线的最大绝对误差。 |
| `nrmse_vs_baseline` | 相对基线的归一化均方根误差。 |

