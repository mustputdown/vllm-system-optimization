# 负载拐点扫描 · 20261209T153307Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze.py](../../../analyze.py) | raw/ 的请求、步骤、遥测或 trace | analysis/ 下的聚合与归因文件 |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `summary.csv` | 逐轮统计表，供检查和重算。 | [summary.csv](summary.csv) |
| `aggregate.json` | 按阶段/负载合并各重复轮次后的均值、离散程度等统计。 | [aggregate.json](aggregate.json) |
| `load-summary.csv` | 负载扫描的逐轮或分组统计表。 | [load-summary.csv](load-summary.csv) |
| `change-point.json` | 负载扫描的候选拐点及相应指标。 | [change-point.json](change-point.json) |
| `*.png` | 从记录重绘的图，数值来源见同次运行的 JSON/CSV。 | [baseline-curves.png](baseline-curves.png) |
| `*.validation.json` | 单窗口的完成数、token 工作量及长度校验。 | [rate-12_rep-1.validation.json](rate-12_rep-1.validation.json) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python application/experiments/load_sweep/analyze.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。
