# NUMA 亲和性服务验证

检验传输校准中的位置因素能否在完整服务中带来收益。

## 负载与实验步骤

使用 runtime_policies 三组冻结输入。只绑定本实验服务到 GPU 邻近的允许 CPU，客户端维持自身亲和性。

通过本目录 run.py 加载本目录计划，输出写入本目录 runs/。本地绑定后解除绑定恢复；比较来源由 followup 记录。

当前默认计划的阶段如下。每轮含义以对应输入清单为准。

| 阶段 | 重复次数 | token 预算 |
|---|---:|---:|
| numa_local | 2 | 2048 |
| numa_restore | 2 | 2048 |

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/runtime_policies/workloads.json)

| 文件 | 在实验中的作用 |
|---|---|
| [followup-plan.json](followup-plan.json) | 后续服务对照的阶段与比较来源。 |
| [plan.json](plan.json) | 本实验的阶段、重复次数、固定参数和验收配置。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/numa_vllm --gpu 2
```

对应完整流程为 `runtime`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python system_software/experiments/numa_vllm/prepare.py "$REFERENCE_RUN" --gpu 2
EXPERIMENT_PLAN="$PWD/system_software/experiments/numa_vllm/followup-plan.json" GPU_INDEX=2 python system_software/experiments/numa_vllm/run.py
```

命令中的 REFERENCE_RUN 或 DIAGNOSTIC_RUN 应设为已完成的前置运行目录；NUMA 计划还需使用当前机器允许的 CPU 和本次参考来源。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

本目录 run.py 读取本目录计划；analyze.py 处理本次亲和性对照。计划中的 reference_run 与允许 CPU 应由本次 follow-up 确定。

[experiment.json](experiment.json) 声明冻结输入位置；本目录计划中的 service 配置声明源码覆盖、环境变量和启动标记。公共执行器只执行这些配置，不按实验名称选择实现。

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 分析入口：读取本次 raw/，生成分组统计、检查或 trace 归因，写入同次 analysis/。 |
| [prepare.py](prepare.py) | 读取当前 GPU 拓扑和进程允许 CPU，为本实验生成绑定列表与本次 reference_run，写入 followup-plan.json。 |
| [run.py](run.py) | 采集入口：按本实验计划启动服务或设备测量，将本次记录写入 runs/<时间点>/raw/。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。


本实验离线处理入口：

```bash
python system_software/experiments/numa_vllm/analyze.py "$RUN_DIR"
```

RUN_DIR 指向本实验的一次运行根目录；summarize 如需跨实验来源，应先由本实验 follow-up 或 tools/ 研究入口写入来源清单。
