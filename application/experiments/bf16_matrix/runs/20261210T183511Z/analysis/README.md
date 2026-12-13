# 冻结 cuBLASLt 算法服务验证 · 20261210T183511Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [summarize.py](../../../summarize.py) | 本次原始记录与已计算的分析结果 | analysis/ 的统计、比较或实验总结 |
| [plot.py](../../../plot.py) | analysis/ 中的实验比较数据 | analysis/ 的实验图 |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `audit.json` | 工作量、抢占、环境干扰及来源检查的派生结果。 | [audit.json](audit.json) |
| `summary.csv` | 逐轮统计表，供检查和重算。 | [summary.csv](summary.csv) |
| `aggregate.csv` | 上述分组统计的表格形式。 | [aggregate.csv](aggregate.csv) |
| `aggregate.json` | 按阶段/负载合并各重复轮次后的均值、离散程度等统计。 | [aggregate.json](aggregate.json) |
| `step-summary.json` | 步骤日志按测量窗口归组后的预算范围和耗时统计。 | [step-summary.json](step-summary.json) |
| `cpu-and-classes.json` | 按请求类别和窗口计算的自身进程 CPU 指标与性能统计。 | [cpu-and-classes.json](cpu-and-classes.json) |
| `text-diagnostics.json` | 相同请求在对照阶段的生成文本比较。 | [text-diagnostics.json](text-diagnostics.json) |
| `FINDINGS.md` | 冻结 cuBLASLt 算法的局部收益、混合服务差异及适用限制。 | [FINDINGS.md](FINDINGS.md) |
| `REPORT.md` | 根据同次数据生成的实验分析文字与结果入口。 | [REPORT.md](REPORT.md) |
| `final-checks.json` | 结构化记录，包含 `formal_performance_windows`、`formal_requests`、`controlled_unprofiled_windows`、`controlled_requests`、`quality_question_evaluations`、`all_fixed_work`、`zero_formal_preemptions`、`no_observed_foreign_gpu_processes`。 | [final-checks.json](final-checks.json) |
| `results.png` | 由本次分析生成的图。 | [results.png](results.png) |
| `results.svg` | 由本次分析生成的图。 | [results.svg](results.svg) |
| `summary.json` | 候选与基线的综合比较、质量统计和相应实验范围。 | [summary.json](summary.json) |


## 源码核验记录

[source-checks.json](source-checks.json)保存原运行检查值及来源。已有源码副本被清理时，重算统计沿用已记录检查，origin 明确说明其来源。
