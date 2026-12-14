# BF16、FP8 与 Marlin 服务对照

评估线性算子精度/后端变化的服务收益和质量代价。

## 负载与实验步骤

共享 ShareGPT512，16 req/s；BF16 输出/缓存、预算 2048、显存预算 0.9。质量使用共享 GSM8K 全部 1319 题，max_tokens 512、并发 64。

run.py 按计划进行基线、候选与恢复，并在独立窗口评估质量。prepare_followup.py 为权重低比特方案设置显式比较来源；analyze.py 计算组内效果。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| baseline_before | 2 | 由服务配置确定 |
| fp8_candidate | 2 | 由服务配置确定 |
| baseline_after | 2 | 由服务配置确定 |

质量评估使用项目根 data/raw/gsm8k_test.jsonl 的 1319 题，逐题结果写入对应运行阶段。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [plan_weight_only.json](plan_weight_only.json) | Marlin 权重量化后端的对照配置。 |
| [prepare_followup.py](prepare_followup.py) | 根据已完成运行生成权重低比特后续计划。 |
| [quality.py](../../../common/quality.py) | GSM8K 请求、逐题输出保存和固定答案解析。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |
| [summarize_layers.py](summarize_layers.py) | 从精度运行中读取性能、显存、质量和 CPU 资源汇总。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/linear_precision --gpu 2
```

对应完整流程为 `linear-precision`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python system_software/experiments/linear_precision/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [prepare_followup.py](prepare_followup.py) | 生成本实验后续精度方案的计划，保留前置运行关联。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [summarize_layers.py](summarize_layers.py) | 逐层分析：整理局部精度和 kernel 行为，输出同次诊断的分析摘要。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

