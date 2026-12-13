# 真实矩阵覆盖与 pairdot 开发 · 20261211T065509Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

本次状态记录为 `completed`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `measurements.json` | 微基准的原始测量行 rows，以及环境、形状、配置或输入构造参数；计时单位以各字段名和脚本为准。 | [measurements.json](measurements.json) |
| `*.ptx` | 生成的 PTX，用于编译资源和指令机制分析。 | `pairdot_swiglu.ptx` |
| `*.ttir` | Triton 编译中间表示，用于计算/类型及动态参数检查。 | `pairdot_swiglu.ttir` |
| `*.cubin` | 编译得到的 CUDA 二进制，用于记录实际生成的 kernel。 | `pairdot_swiglu.cubin` |
| `*.ttgir` | Triton GPU 层中间表示，用于检查布局和编译配置。 | `pairdot_swiglu.ttgir` |

## measurements.json 的主要内容

示例文件为 [measurements.json](measurements.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `options` | 候选算法、workspace、归约属性、误差和初筛耗时。 |
| `selected` | 通过筛选并冻结的候选配置。 |
| `paired_ms` | 对应条件的时间，单位 ms；条件由字段前缀区分。 |
| `speedup_vs_original` | 基线与候选耗时之比，大于 1 表示候选更快。 |
| `speedup_vs_lt` | 基线与候选耗时之比，大于 1 表示候选更快。 |
| `lt_hit` | 该行的 lt_hit 条件或测量值，与该文件的配置和同列其他行对照。 |

> 编译缓存不随项目上传；表中 PTX、Triton IR 和 cubin 文件可在复现实验时重新生成。
