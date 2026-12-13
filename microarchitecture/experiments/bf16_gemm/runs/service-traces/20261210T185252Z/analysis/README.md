# 真实权重 BF16 矩阵筛选 · 20261210T185252Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze_launches.py](../../../../analyze_launches.py) | raw/ 各阶段 traces/ | analysis/launch-resources.json |
| [compiler_variants.py](../../../../../../../system_software/experiments/bf16_fusion/analyze.py) | raw/ 服务日志及窗口，服务自己的编译缓存 | analysis/compiler-variants.json |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `launch-resources.json` | kernel launch 的配置及资源元数据。 | [launch-resources.json](launch-resources.json) |

