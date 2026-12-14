# 自身服务调用栈诊断

采集 Python 调用栈，寻找输入准备、模型执行和结果回读等路径的停留位置。

## 负载与实验步骤

使用共享 ShareGPT 输入压测自身服务，py-spy 以约 49 Hz、20 秒窗口采样；栈观测用于路径定位。

run.py 组织负载与采样；launcher.py 启动服务子进程后成为 tracer；render.py 将折叠栈转换为火焰图和热点统计。原始栈与分析产物分别保存。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [launcher.py](launcher.py) | 启动自身服务后执行 py-spy，保存原始折叠栈。 |
| [render.py](render.py) | 读取折叠栈，生成火焰图与栈热点统计。 |
| [run.py](run.py) | 实验启动入口，组织服务或设备测量及结果保存。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/call_stacks --gpu 2
```

对应完整流程为 `call-stacks`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python system_software/experiments/call_stacks/run.py
```

调用栈采集需要安装 profiling 可选依赖，使 py-spy 可通过 PATH 调用。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [render.py](render.py) | 栈分析与探索图：读取本实验 folded 栈记录，生成局部火焰图与统计。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [launcher.py](launcher.py) | 调用栈采样的被观测服务进程入口，与本目录 run.py 配合定位自身进程。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

