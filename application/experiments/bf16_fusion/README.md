# 初版投影与激活融合服务验证

验证在部分矩阵形状上融合投影与激活，是否能转化为完整服务收益。

## 负载与实验步骤

共享 bf16_service 四组负载：ShareGPT512、decode1、decode32、decode64。所有阶段使用相同冻结请求和到达时刻。

先完成 source_bf16_fusion 数值检查，再运行基线、融合和恢复对照及质量任务。continue_dynamic.py 串行进入动态激活修正，关联记录写回本次运行。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| baseline_before | 2 | 2048 |
| bf16_fusion | 3 | 2048 |
| baseline_after | 2 | 2048 |

质量评估使用项目根 data/raw/gsm8k_test.jsonl 的 1319 题，逐题结果写入对应运行阶段。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/bf16_service/workloads.json)
- [workload-manifest.json](../../../data/workloads/bf16_service/workload-manifest.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [continue_dynamic.py](../../../tools/run_dynamic_fusion.py) | 在初版融合完成后启动动态激活修正实验。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/bf16_fusion --gpu 2
```

对应完整流程为 `fusion`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python application/experiments/bf16_fusion/run.py
```

独立执行 run.py 前应完成候选源码构建与局部验证。包含前置步骤的研究入口为 [run_bf16_fusion_study.py](../../../tools/run_bf16_fusion_study.py)。输入重新生成会改变实验条件，已有结果重测使用所链接的冻结输入。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

[experiment.json](experiment.json) 声明冻结输入位置；本目录计划中的 service 配置声明源码覆盖、环境变量和启动标记。公共执行器只执行这些配置，不按实验名称选择实现。

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [continue_dynamic.py](../../../tools/run_dynamic_fusion.py) | 串行关联初版与动态修正，调度动态实验本地入口并记录来源。 |
| [finalize.py](finalize.py) | 联合核验：读取已完成运行及显式关联来源，补充完整性检查、独立验证和最终结论。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

