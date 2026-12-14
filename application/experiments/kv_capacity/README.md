# KV 容量因果对照

检验负载拐点附近的延迟突变是否与 KV 容量不足及抢占重算有关。

## 负载与实验步骤

共享 ShareGPT 512 条，完整输入/输出工作量一致。原配置补测 14、15、16 req/s；容量干预与恢复在 16 req/s 比较。

原配置显存预算 0.8，干预提高到 0.9，再恢复 0.8。run.py 保存逐请求结果、服务指标和进程观测，analyze.py 检查抢占、容量及前后漂移。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| A_before | 2 | 由服务配置确定 |
| B_more_kv | 3 | 由服务配置确定 |
| A_after | 2 | 由服务配置确定 |

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/kv_capacity --gpu 2
```

对应完整流程为 `kv-capacity`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python application/experiments/kv_capacity/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

