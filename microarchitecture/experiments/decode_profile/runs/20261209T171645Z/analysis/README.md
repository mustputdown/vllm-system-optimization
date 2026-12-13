# Decode 时间线与设备校准 · 20261209T171645Z · 分析结果

实验步骤与源码入口见 [实验说明](../../../README.md)。

这些文件由离线检查、聚合、归因或绘图产生。对应输入见 [raw 数据说明](../raw/README.md)。

## 处理脚本与输入输出

| 脚本 | 输入 | 输出 |
|---|---|---|
| [analyze.py](../../../analyze.py) | raw/ 的请求、步骤、遥测或 trace | analysis/ 下的聚合与归因文件 |
| [compare.py](../../../compare.py) | 受控与混合运行的原始记录及已有分析 | analysis/ 中的对照图和流量模型 |

分析脚本使用时间点目录作为运行标识，通过 common/artifacts.py 定位 raw/ 和 analysis/。重跑离线处理沿用同一个编号。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `comparison.json` | 候选与基线的派生比较，包括恢复基线是否完成。 | [comparison.json](comparison.json) |
| `performance.csv` | 按列保存的测量或分析表，首行为列名。 | [performance.csv](performance.csv) |
| `trace-summary.json` | 原始 trace 按 kernel 类别、持续时间和区间并集生成的汇总。 | [trace-summary.json](trace-summary.json) |
| `kernels-batch-1.csv` | 按列保存的测量或分析表，首行为列名。 | [kernels-batch-1.csv](kernels-batch-1.csv) |
| `kernels-batch-32.csv` | 按列保存的测量或分析表，首行为列名。 | [kernels-batch-32.csv](kernels-batch-32.csv) |
| `kernels-batch-128.csv` | 按列保存的测量或分析表，首行为列名。 | [kernels-batch-128.csv](kernels-batch-128.csv) |
| `weight-traffic-model.json` | JSON 记录，顶层字段为 `linear_weight_bytes_estimate`、`linear_weight_GiB_estimate`、`copy_bandwidth_GB_s`、`weight_stream_reference_ms`、`assumptions`。 | [weight-traffic-model.json](weight-traffic-model.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [analysis.log](analysis.log) |
| `*.png` | 从记录重绘的图，数值来源见同次运行的 JSON/CSV。 | [decode-evidence.png](decode-evidence.png) |

## 如何重算

先查看实验 README 中的分析顺序。以下为调用形式，RUN_DIR 指向该时间点目录：

```bash
python microarchitecture/experiments/decode_profile/analyze.py "$RUN_DIR"
```

综合汇总、跨运行比较和绘图的附加参数见实验 README。结果按同次 raw/ 记录解释，部分失败运行的分析也只能覆盖已有记录。
