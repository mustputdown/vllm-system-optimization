# 动态预算控制器

在同步单 GPU 调度中，根据已完成步骤的耗时估计 prefill 成本；第二版再加入压力条件和等待时间反馈。

## 负载与实验步骤

控制器验证构造固定 seed 的边界状态；每版各检查 40000 项预算边界和确定性。服务负载由 runtime_policies 提供。

先执行两版控制器的局部验证，再通过 runtime_policies 比较静态预算、第一版和 balanced 修正。局部边界通过后仍需服务指标和质量评估。

## 输入与源码入口

本实验的输入构造或外部数据来源已在上文说明；随机状态、形状和实际版本由对应验证脚本及结果记录确定。

| 文件 | 在实验中的作用 |
|---|---|
| [balanced.py](balanced.py) | 第二版压力条件与等待时间反馈控制器。 |
| [policy.py](policy.py) | 第一版步时反馈预算控制器。 |
| [scheduler.py](scheduler.py) | 接入真实 vLLM Scheduler 并记录步骤成本。 |
| [validate.py](validate.py) | 局部数值、状态或运行路径验证入口，范围见上文。 |
| [validate_balanced.py](validate_balanced.py) | 第二版控制器的边界与确定性检查。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/adaptive_scheduler --gpu 2
```

对应完整流程为 `runtime`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python application/experiments/adaptive_scheduler/validate.py
python application/experiments/adaptive_scheduler/validate_balanced.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [validate.py](validate.py) | 局部验证采集：执行数值、形状、回退或性能检查，保存逐用例结果。 |
| [validate_balanced.py](validate_balanced.py) | 第二版调度策略的局部验证，保存独立用例记录。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [balanced.py](balanced.py) | 第二版预算策略实现，结合压力识别、排队老化和预算回退；由本实验验证脚本及服务调度器调用。 |
| [policy.py](policy.py) | 首版反馈预算计算，根据已观测步时更新下一步预算。 |
| [scheduler.py](scheduler.py) | vLLM 调度接入及轻量步骤采集，将本轮状态写入调用实验的 raw/。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

