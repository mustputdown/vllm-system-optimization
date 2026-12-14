# 多负载调度与页表服务对照

在共同服务协议下，分别检验固定预算、反馈调度和页表增量同步。

## 负载与实验步骤

跨层共享的 runtime_policies 输入含 ShareGPT128、64 并发 decode、96 条阶段切换压力请求。合成长度压力输入用于性能分析。

默认计划逐项启用候选，避免叠加混淆；balanced 使用单独计划修正第一版策略。audit.py 检查工作量、抢占、类内指标及运行干扰，质量运行单独进行。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| baseline_before | 2 | 2048 |
| dirty_rows | 2 | 2048 |
| static_512 | 2 | 512 |
| static_4096 | 2 | 4096 |
| adaptive | 2 | 4096 |
| baseline_after | 2 | 2048 |

质量评估使用项目根 data/raw/gsm8k_test.jsonl 的 1319 题，逐题结果写入对应运行阶段。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/runtime_policies/workloads.json)
- [workload-manifest.json](../../../data/workloads/runtime_policies/workload-manifest.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [analyze_controller.py](analyze_controller.py) | 读取步骤日志，检验控制器成本估计和反馈行为。 |
| [audit.py](audit.py) | 检查实际工作量、运行条件、输出及数据来源。 |
| [followup-balanced-plan.json](followup-balanced-plan.json) | 调度后续流程生成的 balanced 计划。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [plan_balanced.json](plan_balanced.json) | 第二版 balanced 调度的实验配置。 |
| [prepare.py](prepare.py) | 输入准备脚本，生成本实验使用的冻结请求与来源清单。 |
| [quality_run.py](quality_run.py) | 独立完整 GSM8K 评估入口，输出到 runs/quality/。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/runtime_policies --gpu 2
```

对应完整流程为 `runtime`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python application/experiments/runtime_policies/run.py
```

独立执行 run.py 前应完成候选源码构建与局部验证。包含前置步骤的研究入口为 [run_runtime_study.py](../../../tools/run_runtime_study.py)。输入重新生成会改变实验条件，已有结果重测使用所链接的冻结输入。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

[experiment.json](experiment.json) 声明冻结输入位置；本目录计划中的 service 配置声明源码覆盖、环境变量和启动标记。公共执行器只执行这些配置，不按实验名称选择实现。

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [analyze_controller.py](analyze_controller.py) | 控制器分析：将预算预测与实测步时对齐，计算误差、分位数和阶段表现。 |
| [audit.py](audit.py) | 专项检查：核验固定工作量、来源、文本或环境；不启动性能实验。 |
| [finalize.py](finalize.py) | 联合核验：读取已完成运行及显式关联来源，补充完整性检查、独立验证和最终结论。 |
| [prepare.py](prepare.py) | 输入准备：构造冻结请求与输入来源清单；不把输入数据当作测量结果。 |
| [quality_run.py](quality_run.py) | 质量采集：单独执行完整题集，输出题目、答案与正确性，不计入固定工作量性能窗口。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

