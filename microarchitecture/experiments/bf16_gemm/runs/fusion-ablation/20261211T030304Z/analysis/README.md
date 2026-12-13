# 真实权重 BF16 矩阵筛选 · 20261211T030304Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze_launches.py](../../../../analyze_launches.py) | raw/ 各阶段 traces/ | analysis/launch-resources.json |
| [compiler_variants.py](../../../../../../../system_software/experiments/bf16_fusion/analyze.py) | raw/ 服务日志及窗口，服务自己的编译缓存 | analysis/compiler-variants.json |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。



处理入口为 [prepare_analysis.py](../../../../prepare_analysis.py)；传入本次运行目录，读取 raw/，不会启动模型服务。

| 文件 | 内容 |
|---|---|
| [measurement-summary.json](measurement-summary.json) | 本实验供报告使用的局部测量摘要：筛选有效条件，保留用例或重复轮次，成对计时预先计算中位数。 |
| [input-sources.json](input-sources.json) | 逐个分析产物所读取的 raw 相对路径与 SHA256，用于追溯本次处理的真实输入。 |

```bash
python microarchitecture/experiments/bf16_gemm/prepare_analysis.py microarchitecture/experiments/bf16_gemm/runs/fusion-ablation/20261211T030304Z
```
