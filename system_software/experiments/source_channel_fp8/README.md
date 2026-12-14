# 逐通道 FP8 源码与服务验证

在 BF16 权重加载后的量化转换处使用逐输出通道尺度，评估精度和性能权衡。

## 负载与实验步骤

局部验证使用真实 Qwen down-projection 权重与 CUTLASS kernel；服务使用 runtime_policies 输入，质量使用完整 GSM8K。

build.py 生成 fp8 overlay，validate_gpu.py 检查真实 GPU 数值与执行路径。run_after.py 等待调度/NUMA 流程结束后，串行比较逐张量 FP8、逐通道 FP8 和 BF16 恢复。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| fp8_tensor | 2 | 2048 |
| fp8_channel | 2 | 2048 |
| bf16_restore | 2 | 2048 |

质量评估使用项目根 data/raw/gsm8k_test.jsonl 的 1319 题，逐题结果写入对应运行阶段。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/runtime_policies/workloads.json)

| 文件 | 在实验中的作用 |
|---|---|
| [build.py](build.py) | 读取固定版本安装源码，生成本地覆盖、补丁和源码 hash。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [run_after.py](../../../tools/run_channel_fp8.py) | 在前置流程完成后执行逐通道 FP8 的局部与服务验证。 |
| [validate_gpu.py](validate_gpu.py) | 真实权重与 GPU kernel 的数值、性能及执行路径验证。 |
| [overlay/](overlay) | build.py 生成的原版/候选源码及进程局部加载入口。 |
| [source-manifest.json](source-manifest.json) 与本目录 patch | 构建时记录安装源码版本、hash 和修改差分。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/source_channel_fp8 --gpu 2
```

对应完整流程为 `runtime`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python system_software/experiments/source_channel_fp8/build.py
GPU_INDEX=2 python system_software/experiments/source_channel_fp8/validate_gpu.py
python tools/run_channel_fp8.py "$REFERENCE_RUN"
```

命令中的 REFERENCE_RUN 或 DIAGNOSTIC_RUN 应设为已完成的前置运行目录；NUMA 计划还需使用当前机器允许的 CPU 和本次参考来源。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

[experiment.json](experiment.json) 声明冻结输入位置；本目录计划中的 service 配置声明源码覆盖、环境变量和启动标记。公共执行器只执行这些配置，不按实验名称选择实现。

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [build.py](build.py) | 实现准备：基于指定版本源码生成本地覆盖和源码来源清单；不采集服务性能。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [run_after.py](../../../tools/run_channel_fp8.py) | 等待前置研究完成，使用本目录计划与入口执行逐通道 FP8 对照。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |
| [validate_gpu.py](validate_gpu.py) | GPU 局部数值检查采集，保存验证原文。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。


本实验离线处理入口：

```bash
python system_software/experiments/source_channel_fp8/analyze.py "$RUN_DIR"
python system_software/experiments/source_channel_fp8/summarize.py "$RUN_DIR"
```

RUN_DIR 指向本实验的一次运行根目录；summarize 如需跨实验来源，应先由本实验 follow-up 或 tools/ 研究入口写入来源清单。
