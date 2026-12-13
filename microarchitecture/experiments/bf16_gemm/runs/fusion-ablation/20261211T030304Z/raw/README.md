# 真实权重 BF16 矩阵筛选 · 20261211T030304Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `config` | 该行的 config 条件或测量值，与该文件的配置和同列其他行对照。 |
| `paired_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `same_dot_output_nrmse` | 该行的 same_dot_output_nrmse 条件或测量值，与该文件的配置和同列其他行对照。 |
| `bit_equal` | 该行的 bit_equal 条件或测量值，与该文件的配置和同列其他行对照。 |
| `native_cuda_activation_nrmse_vs_compiled_same_projection` | 该行的 native_cuda_activation_nrmse_vs_compiled_same_projection 条件或测量值，与该文件的配置和同列其他行对照。 |
| `native_cuda_equal_fraction_vs_eager_bf16_silu_multiply` | 该行的 native_cuda_equal_fraction_vs_eager_bf16_silu_multiply 条件或测量值，与该文件的配置和同列其他行对照。 |
| `fusion_speedup` | 基线与候选耗时之比，大于 1 表示候选更快。 |
| `intermediate_write_read_bytes_eliminated_per_layer` | 该行的 intermediate_write_read_bytes_eliminated_per_layer 条件或测量值，与该文件的配置和同列其他行对照。 |
| `note` | 该行的 note 条件或测量值，与该文件的配置和同列其他行对照。 |

