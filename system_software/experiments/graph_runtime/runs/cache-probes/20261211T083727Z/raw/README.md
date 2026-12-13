# 图执行运行时诊断 · 20261211T083727Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `results.json` | 局部验证的数值、性能和运行路径结果。 | [results.json](results.json) |

## results.json 的主要内容

示例文件为 [results.json](results.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `pattern` | 该行的 pattern 条件或测量值，与该文件的配置和同列其他行对照。 |
| `pairs_ns_per_call` | 该行的 pairs_ns_per_call 条件或测量值，与该文件的配置和同列其他行对照。 |
| `median_saved_ns_per_call` | 该行的 median_saved_ns_per_call 条件或测量值，与该文件的配置和同列其他行对照。 |
| `estimated_saved_ms_per_29piece_step` | 该行的 estimated_saved_ms_per_29piece_step 条件或测量值，与该文件的配置和同列其他行对照。 |
| `scope` | 该行的 scope 条件或测量值，与该文件的配置和同列其他行对照。 |

