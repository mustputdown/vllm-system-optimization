# pairdot 源码与独立验证 · 20261211T065939Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `results.json` | 局部验证的数值、性能和运行路径结果。 | [results.json](results.json) |
| `*.ptx` | 生成的 PTX，用于编译资源和指令机制分析。 | `pairdot_swiglu.ptx` |
| `*.ttir` | Triton 编译中间表示，用于计算/类型及动态参数检查。 | `pairdot_swiglu.ttir` |
| `*.cubin` | 编译得到的 CUDA 二进制，用于记录实际生成的 kernel。 | `pairdot_swiglu.cubin` |
| `*.ttgir` | Triton GPU 层中间表示，用于检查布局和编译配置。 | `pairdot_swiglu.ttgir` |

## results.json 的主要内容

示例文件为 [results.json](results.json)。

- numeric 每行对应一个 M、权重层和输入尺度的数值检查；m 是矩阵行数，layer 是模型层号，scale 是输入缩放因子。
- performance 每行对应一个 M；pairs 保存交替执行的基线与候选配对计时，时间单位为毫秒。speedup 是每组基线/候选耗时比的中位数，大于 1 表示候选更快。
- fallback_equal、cuda_graph_equal、torch_compile_equal 分别记录回退、图捕获和编译路径的一致性检查。routing_sha256 和 kernel_sha256 标识本次检查使用的路由及 kernel。
- nrmse 是 sqrt(mean((候选−参考)²) / mean(参考²))。参考先用 FP32 矩阵乘得到投影并舍入到 BF16，再执行匹配服务的编译激活。max_nrmse 是 numeric 中的最大值。


本次离线处理的文件、字段与脚本见 [analysis 说明](../analysis/README.md)。

> 编译缓存不随项目上传；表中 PTX、Triton IR 和 cubin 文件可在复现实验时重新生成。
