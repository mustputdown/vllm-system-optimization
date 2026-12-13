# 多负载调度与页表服务对照 · 20261210T165515Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze.py](../../../analyze.py) | raw/ 的请求、步骤、遥测或 trace | analysis/ 下的聚合与归因文件 |
| [audit.py](../../../audit.py) | raw/ 的请求、冻结输入、进程与 GPU 记录 | analysis/ 下的工作量、文本与环境检查 |
| [analyze_controller.py](../../../analyze_controller.py) | raw/ 的步骤预算和耗时记录 | analysis/controller-model-diagnostics.json |
| [summarize.py](../../../summarize.py) | 本次原始记录与已计算的分析结果 | analysis/ 的统计、比较或实验总结 |
| [plot.py](../../../plot.py) | analysis/ 中的实验比较数据 | analysis/ 的实验图 |
| [finalize.py](../../../finalize.py) | 已完成的本次与关联实验分析 | analysis/ 的综合检查与总结 |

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
| `controller-model-diagnostics.json` | 反馈调度成本估计与实际步骤耗时的对照。 | [controller-model-diagnostics.json](controller-model-diagnostics.json) |
| `INDEX.md` | 根据同次数据生成的实验分析文字与结果入口。 | [INDEX.md](INDEX.md) |
| `INTERPRETATION.md` | 调度、页表干预及反馈控制器的因果解释、负结果与采用边界。 | [INTERPRETATION.md](INTERPRETATION.md) |
| `REPORT.md` | 根据同次数据生成的实验分析文字与结果入口。 | [REPORT.md](REPORT.md) |
| `final-checks.json` | 结构化记录，包含 `formal_performance_windows`、`new_performance_requests`、`new_quality_question_evaluations`、`source_unchanged`、`audits`、`excluded_pilot`、`hardware_pmu_available`、`kernel_schedstat_wait_enabled`。 | [final-checks.json](final-checks.json) |
| `summary.json` | 候选与基线的综合比较、质量统计和相应实验范围。 | [summary.json](summary.json) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python application/experiments/runtime_policies/analyze.py "$RUN_DIR"
python application/experiments/runtime_policies/audit.py "$RUN_DIR"
python application/experiments/runtime_policies/analyze_controller.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。
