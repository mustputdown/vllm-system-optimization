# 本轮提交索引

本轮实现并验证了通用状态冗余消除、两版在线资源分配、进程级NUMA亲和性，以及FP8逐通道权重尺度的源码对接。未将固定数据集调参、局部倍数或上游kernel收益冒称为新增源码的通用整体加速。

- `report/REPORT.md`：应用/动态策略/亲和性、完整GSM8K和形式化讨论的机器数据生成报告。
- `INTERPRETATION.md`：测量→原因→干预→验证的解释、负结果和采用结论。
- `summary.json`：分组对照、质量差值、原始运行目录。
- 系统软件新增源码结果：`system_software/experiments/source_channel_fp8/runs/20261210T172822Z/CHANNEL_RESULTS.md`，补丁`system_software/experiments/source_channel_fp8/fp8.patch`。
- 应用通用源码补丁：`application/experiments/source_block_table/block_table.patch`；在线控制实现：`application/experiments/adaptive_scheduler/`。
- GPU机制原始trace：`microarchitecture/experiments/block_table_transfer/runs/20261210T171517Z/`；实际权重FP8算子检查：`system_software/experiments/source_channel_fp8/runs/gpu-validation/20261210T172820Z/`。
- 一键入口：激活既有Conda环境，在项目根执行`python tools/run_runtime_study.py --gpu 2 --port 18882`。需确认该GPU已分配且空闲；全流程串行，不改全局配置。逐步说明见根目录`README.md`与各实验README。

请求级原文、长度/到达时刻、分位数、CPU快照、GPU遥测、调度步日志、版本清单和源码快照保存在每个实际运行目录。来源目录区分新测与显式历史reference，不把预热、GPU profiler、质量题次计作固定工作量性能请求。曾与自身校准重叠的先导基线整组排除，保留`excluded.json`和失败日志。

TPOT p95是每请求平均token时间的分位数，不等于真实单token间隔分布的p95。硬件PMU和内核调度等待在本环境不可用；未填入推测的计数器数据。形式化部分是带前提的归纳不变量与预算界讨论，未声称机器检查的全系统等价证明。

最终统计：78个正式窗口、7488条固定工作量性能请求、7914道质量题次；详见final-checks.json。GPU2已释放，共享源码SHA不变，候选默认关闭。完整系统源码结果和性能/质量图分别位于source_channel_fp8运行目录的CHANNEL_RESULTS.md与precision-source-comparison.png。
