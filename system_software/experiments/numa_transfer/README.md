# NUMA 与 pinned H2D 校准

检查进程 CPU 位置、实际页分布与 pinned H2D 传输耗时的关系。

## 负载与实验步骤

构造 4 KiB–64 MiB pinned 张量；按 unbound、remote、local、local、remote、unbound 在独立进程中测量。

run.py 选择允许 CPU 并启动六个 worker；worker.py 分配、首次填充、校验 tensor，记录 VMA/numa_maps 和 event/wall 计时；analyze.py 按位置和尺寸汇总。

## 输入与源码入口

本实验的输入构造或外部数据来源已在上文说明；随机状态、形状和实际版本由对应验证脚本及结果记录确定。

| 文件 | 在实验中的作用 |
|---|---|
| [analyze.py](analyze.py) | 读取已有运行目录，检查或聚合测量结果。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |
| [worker.py](worker.py) | 独立进程的 CPU 绑定、pinned tensor 测量及页位置检查。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/numa_transfer --gpu 2
```

对应完整流程为 `runtime`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python system_software/experiments/numa_transfer/run.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [worker.py](worker.py) | NUMA 受控传输的子进程测量实现，按指定 CPU 绑定采集主机到设备计时。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

