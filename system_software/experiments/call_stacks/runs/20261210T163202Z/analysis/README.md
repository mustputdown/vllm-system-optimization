# 自身服务调用栈诊断 · 20261210T163202Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [render.py](../../../render.py) | raw/stacks.folded | analysis/ 中的栈统计与火焰图 |
| [summarize.py](../../../summarize.py) | 本次原始记录与已计算的分析结果 | analysis/ 的统计、比较或实验总结 |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `RESULTS.md` | 本次原始记录的分析说明，统计来源应与同目录 JSON/CSV 对照。 | [RESULTS.md](RESULTS.md) |
| `evidence.json` | 调用栈采样时的负载、服务状态与来源。 | [evidence.json](evidence.json) |
| `functions.csv` | 按函数整理的调用栈观测统计。 | [functions.csv](functions.csv) |
| `flamegraph.svg` | 从 stacks.folded 渲染的调用链观测图。 | [flamegraph.svg](flamegraph.svg) |
| `final-checks.json` | 该次后处理对完整性和实验条件的检查。 | [final-checks.json](final-checks.json) |
| `stack-summary.json` | 原始折叠栈的观测总量和热点汇总。 | [stack-summary.json](stack-summary.json) |
| `postprocess-provenance.json` | 本次后处理使用的文件及来源记录。 | [postprocess-provenance.json](postprocess-provenance.json) |
| `*.html` | 图表或火焰图的浏览页面。 | [flamegraph.html](flamegraph.html) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python system_software/experiments/call_stacks/render.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。


处理入口为 [prepare_analysis.py](../../../prepare_analysis.py)；传入本次运行目录，读取 raw/，不会启动模型服务。

| 文件 | 内容 |
|---|---|
| [stack-distribution.json](stack-distribution.json) | 解析 folded 栈后得到的 EngineCore 调用树、互斥叶帧计数及回读样本占比。 |
| [input-sources.json](input-sources.json) | 逐个分析产物所读取的 raw 相对路径与 SHA256，用于追溯本次处理的真实输入。 |

```bash
python system_software/experiments/call_stacks/prepare_analysis.py system_software/experiments/call_stacks/runs/20261210T163202Z
```
