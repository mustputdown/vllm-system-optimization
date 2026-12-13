# 页表设备传输机制验证 · 20261210T171517Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `*.trace-summary.json` | 相应原始 trace 的 memcpy 次数、持续时间与事件汇总。 | [baseline.trace-summary.json](baseline.trace-summary.json) |



处理入口为 [prepare_analysis.py](../../../prepare_analysis.py)；传入本次运行目录，读取 raw/，不会启动模型服务。

| 文件 | 内容 |
|---|---|
| [measurement-summary.json](measurement-summary.json) | 本实验供报告使用的局部测量摘要：筛选有效条件，保留用例或重复轮次，成对计时预先计算中位数。 |
| [input-sources.json](input-sources.json) | 逐个分析产物所读取的 raw 相对路径与 SHA256，用于追溯本次处理的真实输入。 |

```bash
python microarchitecture/experiments/block_table_transfer/prepare_analysis.py microarchitecture/experiments/block_table_transfer/runs/20261210T171517Z
```
