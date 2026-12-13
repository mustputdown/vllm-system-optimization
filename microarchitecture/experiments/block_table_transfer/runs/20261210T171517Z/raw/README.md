# 页表设备传输机制验证 · 20261210T171517Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |
| `*.trace.json` | 原始 CPU/CUDA profiler 事件，使用事件时间单位进行分析。 | [baseline.trace.json](baseline.trace.json) |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `batch` | 该行的 batch 条件或测量值，与该文件的配置和同列其他行对照。 |
| `pattern` | 该行的 pattern 条件或测量值，与该文件的配置和同列其他行对照。 |
| `mode` | 该行的 mode 条件或测量值，与该文件的配置和同列其他行对照。 |
| `median_wall_us_per_step` | 该行的 median_wall_us_per_step 条件或测量值，与该文件的配置和同列其他行对照。 |
| `median_gpu_span_us_per_step` | 该行的 median_gpu_span_us_per_step 条件或测量值，与该文件的配置和同列其他行对照。 |
| `wall_us_raw` | 该行的 wall_us_raw 条件或测量值，与该文件的配置和同列其他行对照。 |
| `gpu_span_us_raw` | 该行的 gpu_span_us_raw 条件或测量值，与该文件的配置和同列其他行对照。 |
| `copies_per_128_steps` | 该行的 copies_per_128_steps 条件或测量值，与该文件的配置和同列其他行对照。 |
| `bytes_per_128_steps` | 该行的 bytes_per_128_steps 条件或测量值，与该文件的配置和同列其他行对照。 |
| `validated` | 该行的 validated 条件或测量值，与该文件的配置和同列其他行对照。 |

