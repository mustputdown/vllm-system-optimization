# greedy 采样快路径与服务验证

在满足纯 greedy 等约束时直接 argmax，减少整张 logits 的 FP32 扩宽。

## 负载与实验步骤

局部检查覆盖 3 种 dtype、3 种 batch 和 3 种词表及回退条件。服务使用共享 ShareGPT512、16 req/s、预算 2048。

先 build.py 生成覆盖，再 validate.py 比较 token/logprobs 与采样器计时；run.py 做前基线、候选、恢复对照。audit.py 检查工作量和输出，局部收益与服务效果分别解释。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| baseline_before | 2 | 由服务配置确定 |
| source_fastpath | 2 | 由服务配置确定 |
| baseline_after | 2 | 由服务配置确定 |

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取服务运行目录，比较前基线、快路径和恢复阶段的性能。 |
| [audit.py](audit.py) | 检查实际工作量、运行条件、输出及数据来源。 |
| [build.py](build.py) | 读取固定版本安装源码，生成本地覆盖、补丁和源码 hash。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |
| [validate.py](validate.py) | 接收输出 JSON 路径，检查采样结果、logprobs、回退条件和采样器计时。 |
| [overlay/](overlay) | build.py 生成的原版/候选源码及进程局部加载入口。 |
| [source-manifest.json](source-manifest.json) 与本目录 patch | 构建时记录安装源码版本、hash 和修改差分。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/source_sampler --gpu 2
```

对应完整流程为 `sampler`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python application/experiments/source_sampler/build.py
CUDA_VISIBLE_DEVICES=2 python application/experiments/source_sampler/validate.py application/experiments/source_sampler/runs/validation/unit-results.json
GPU_INDEX=2 python application/experiments/source_sampler/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [audit.py](audit.py) | 专项检查：核验固定工作量、来源、文本或环境；不启动性能实验。 |
| [build.py](build.py) | 实现准备：基于指定版本源码生成本地覆盖和源码来源清单；不采集服务性能。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [validate.py](validate.py) | 局部验证采集：执行数值、形状、回退或性能检查，保存逐用例结果。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

