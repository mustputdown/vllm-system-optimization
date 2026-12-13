# BF16、FP8 与 Marlin 服务对照 · 20261210T152134Z · 分析结果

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
| `aggregate.csv` | 上述分组统计的表格形式。 | [aggregate.csv](aggregate.csv) |
| `aggregate.json` | 按阶段/负载合并各重复轮次后的均值、离散程度等统计。 | [aggregate.json](aggregate.json) |
| `comparison.json` | 候选与基线的派生比较，包括恢复基线是否完成。 | [comparison.json](comparison.json) |
| `validation.json` | 请求长度、完成数等工作量校验。 | [validation.json](validation.json) |
| `trace-summary.json` | 原始 trace 按 kernel 类别、持续时间和区间并集生成的汇总。 | [trace-summary.json](baseline_before/trace-summary.json) |
| `kernels-batch-32.csv` | 按列保存的测量或分析表，首行为列名。 | [kernels-batch-32.csv](baseline_before/kernels-batch-32.csv) |
| `quality-comparison.json` | 质量任务的正确数、差异及区间比较。 | [quality-comparison.json](quality-comparison.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [analysis.log](analysis.log) |
| `*.validation.json` | 单窗口的完成数、token 工作量及长度校验。 | [rate-16_rep-1.validation.json](baseline_after/rate-16_rep-1.validation.json) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python system_software/experiments/linear_precision/analyze.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。


处理入口为 [prepare_analysis.py](../../../prepare_analysis.py)；传入本次运行目录，读取 raw/，不会启动模型服务。

| 文件 | 内容 |
|---|---|
| [input-sources.json](input-sources.json) | 逐个分析产物所读取的 raw 相对路径与 SHA256，用于追溯本次处理的真实输入。 |
| [fp8_candidate/quality-summary.json](fp8_candidate/quality-summary.json) | 该阶段完整题集的题数与正确数，排除逐题文本，供速度/质量对照图读取。 |
| [baseline_before/quality-summary.json](baseline_before/quality-summary.json) | 该阶段完整题集的题数与正确数，排除逐题文本，供速度/质量对照图读取。 |

```bash
python system_software/experiments/linear_precision/prepare_analysis.py system_software/experiments/linear_precision/runs/20261210T152134Z
```
