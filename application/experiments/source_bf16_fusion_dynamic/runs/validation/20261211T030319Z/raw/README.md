# 动态激活融合源码与验证 · 20261211T030319Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `results.json` | 局部验证的数值、性能和运行路径结果。 | [results.json](results.json) |
| `*.ptx` | 生成的 PTX，用于编译资源和指令机制分析。 | `activation_kernel.ptx` |
| `*.ttir` | Triton 编译中间表示，用于计算/类型及动态参数检查。 | `activation_kernel.ttir` |
| `*.cubin` | 编译得到的 CUDA 二进制，用于记录实际生成的 kernel。 | `activation_kernel.cubin` |
| `*.ttgir` | Triton GPU 层中间表示，用于检查布局和编译配置。 | `activation_kernel.ttgir` |

## results.json 的主要内容

示例文件为 [results.json](results.json)。

每条 rows 记录的字段如下。

| 字段 | 含义 |
|---|---|
| `layer` | 实际权重所在模型层。 |
| `m` | 矩阵行数/本次 batch 的实际 M。 |
| `scale` | 输入张量缩放因子。 |
| `nrmse_vs_fp32_rounded_bf16` | 该行的 nrmse_vs_fp32_rounded_bf16 条件或测量值，与该文件的配置和同列其他行对照。 |
| `equal_fraction` | 与基线逐元素相等的比例。 |

> 编译缓存不随项目上传；表中 PTX、Triton IR 和 cubin 文件可在复现实验时重新生成。
