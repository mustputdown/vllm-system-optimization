# 图执行运行时诊断 · 20261211T090910Z · 分析结果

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
| `analysis.json` | GPU 形状覆盖和时间归因结果。 | [analysis.json](baseline/analysis.json) |
| `cpu-analysis.json` | CPU 墙钟与 GPU 活动的关联分析结果。 | [cpu-analysis.json](baseline/cpu-analysis.json) |
| `matrix-shapes.csv` | 按列保存的测量或分析表，首行为列名。 | [matrix-shapes.csv](baseline/matrix-shapes.csv) |
| `runtime-summary.json` | 图诊断中 CPU/GPU 活动、提交和分配的分析汇总。 | [runtime-summary.json](runtime-summary.json) |
| `runtime-analysis.json` | JSON 记录，顶层字段为 `phase`、`actual_graph_modes`、`census_host_by_actual_mode`、`allocator`、`gpu_categories_fraction`、`gpu_kernel_busy_fraction`、`gpu_matrix_role_fraction`、`cpu`、`perstep_launches`、`census_diagnostic_seconds`。 | [runtime-analysis.json](baseline/runtime-analysis.json) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python system_software/experiments/graph_runtime/analyze.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。
