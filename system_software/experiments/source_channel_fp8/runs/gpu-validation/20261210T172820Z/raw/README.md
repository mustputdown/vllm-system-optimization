# 逐通道 FP8 源码与服务验证 · 20261210T172820Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `results.json` | 局部验证的数值、性能和运行路径结果。 | [results.json](results.json) |
| `*.trace.json` | 原始 CPU/CUDA profiler 事件，使用事件时间单位进行分析。 | [channel.trace.json](channel.trace.json) |

## results.json 的主要内容

示例文件为 [results.json](results.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `mode` | 该行的 mode 条件或测量值，与该文件的配置和同列其他行对照。 |
| `median_ms_per_layer` | 该行的 median_ms_per_layer 条件或测量值，与该文件的配置和同列其他行对照。 |
| `raw_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `output_nrmse_by_weight` | 该行的 output_nrmse_by_weight 条件或测量值，与该文件的配置和同列其他行对照。 |
| `dynamic_activation_quant_timed` | 该行的 dynamic_activation_quant_timed 条件或测量值，与该文件的配置和同列其他行对照。 |
| `weights_rotated` | 该行的 weights_rotated 条件或测量值，与该文件的配置和同列其他行对照。 |

