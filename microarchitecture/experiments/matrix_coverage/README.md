# 真实矩阵覆盖与 pairdot 开发

按实际形状和时间占比定位可加速范围，并筛选扩大覆盖的融合配置。

## 负载与实验步骤

原版/初版融合使用同一共享 ShareGPT512；另外用真实三层轮换权重、24 种配置、16 个 M、五次交替配对开发 pairdot。

run.py 通过 matrix_census 分别采集无 profiler 普查、完整 CUDA trace 和短 CPU trace；analyze.py 与 cpu_analysis.py 归因；pairdot_screen.py 筛选候选，再由 source_bf16_pairdot 独立验证。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/bf16_service/workloads.json)
- [tuning.json](../../../data/calibration/bf16_cublaslt/tuning.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [cpu_analysis.py](cpu_analysis.py) | 分析 CPU 准备、提交、回读与 GPU 活动的重叠。 |
| [pairdot_screen.py](pairdot_screen.py) | 按真实覆盖观察筛选扩大形状范围的 pairdot 配置。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py microarchitecture/matrix_coverage --gpu 2
```

对应完整流程为 `pairdot`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python microarchitecture/experiments/matrix_coverage/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [cpu_analysis.py](cpu_analysis.py) | CPU/GPU 关联分析：读取同次短 CPU trace 和 GPU 时间线，计算模型提交与回读重叠。 |
| [pairdot_screen.py](pairdot_screen.py) | pairdot 开发采集：筛选实际形状对应的配置，保存数值及计时记录。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

