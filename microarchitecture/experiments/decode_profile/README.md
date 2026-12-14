# Decode 时间线与设备校准

在无抢占条件下解释并发规模、GPU kernel 和提交空隙对 decode 的影响。

## 负载与实验步骤

受控模式固定 256 输入/384 输出 token，比较并发 1/32/128；短 profiling 采用专用长度。mixed 模式使用共享 ShareGPT512 的混合请求。

run.py 先进行无 profiler 测量，再做独立短 trace，随后调用 calibrate.py。analyze.py 分析时间线，compare.py 对照受控与混合模式；精度微基准和计数器探测另有专用入口。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [calibrate.py](calibrate.py) | 设备拷贝与代表性 GEMM 校准，输出路径由调用者指定。 |
| [compare.py](compare.py) | 比较受控 decode 和混合负载的时间线、性能与流量模型。 |
| [counter_probe.py](counter_probe.py) | 尝试最小硬件计数器采集，记录权限或工具失败。 |
| [marlin_microbench.py](marlin_microbench.py) | 使用实际打包权重解释 Marlin 的形状敏感性。 |
| [precision_microbench.py](precision_microbench.py) | 比较真实 vLLM FP8 CUTLASS 与 BF16 计算。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |
| [workload.py](workload.py) | 受控流式请求和独立 profiling 窗口实现。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py microarchitecture/decode_profile --gpu 2
```

对应完整流程为 `decode-profile`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python microarchitecture/experiments/decode_profile/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [calibrate.py](calibrate.py) | 设备校准采集：测量带宽及真实权重矩阵参考，为本实验解释提供输入。 |
| [compare.py](compare.py) | 跨负载比较：读取受控与混合运行的分析结果，输出对照和流量模型。 |
| [counter_probe.py](counter_probe.py) | 硬件计数器可用性探测，记录实际权限与失败信息。 |
| [marlin_microbench.py](marlin_microbench.py) | Marlin 局部基准采集，保存与服务对照分开的计时。 |
| [precision_microbench.py](precision_microbench.py) | 精度微基准采集：测量指定矩阵/精度实现并保存逐次结果。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [workload.py](workload.py) | 受控 decode/prefill 负载执行器及 profiler 区间标记；由诊断采集入口调用。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

