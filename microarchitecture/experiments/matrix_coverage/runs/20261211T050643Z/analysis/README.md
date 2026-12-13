# 真实矩阵覆盖与 pairdot 开发 · 20261211T050643Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze.py](../../../analyze.py) | raw/ 的请求、步骤、遥测或 trace | analysis/ 下的聚合与归因文件 |
| [cpu_analysis.py](../../../cpu_analysis.py) | raw/ 各阶段的 CPU trace 和步骤记录 | analysis/ 各阶段的 cpu-analysis.json |
| [summarize.py](../../../summarize.py) | 本次原始记录与已计算的分析结果 | analysis/ 的统计、比较或实验总结 |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `analysis.json` | GPU 形状覆盖和时间归因结果。 | [analysis.json](baseline/analysis.json) |
| `cpu-analysis.json` | CPU 墙钟与 GPU 活动的关联分析结果。 | [cpu-analysis.json](baseline/cpu-analysis.json) |
| `matrix-shapes.csv` | 按列保存的测量或分析表，首行为列名。 | [matrix-shapes.csv](baseline/matrix-shapes.csv) |
| `analysis-initial-unresolved.json` | JSON 记录，顶层字段为 `phase`、`trace`、`real_logged_steps`、`markers`、`trace_kernel_span_ms`、`nonmarker_kernel_busy_fraction`、`all_device_activity_busy_fraction`、`marker_gpu_us`、`category_gpu_us`、`coverage`。 | [analysis-initial-unresolved.json](baseline/analysis-initial-unresolved.json) |
| `REPORT.md` | 根据同次数据生成的实验分析文字与结果入口。 | [REPORT.md](REPORT.md) |
| `coverage.png` | 由本次分析生成的图。 | [coverage.png](coverage.png) |
| `coverage.svg` | 由本次分析生成的图。 | [coverage.svg](coverage.svg) |
| `summary.json` | 候选与基线的综合比较、质量统计和相应实验范围。 | [summary.json](summary.json) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python microarchitecture/experiments/matrix_coverage/analyze.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。
