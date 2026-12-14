# 真实矩阵形状诊断插桩

给执行器增加实际 M、prefill/decode 和有序 CPU/GPU 边界标记，为矩阵覆盖与图运行时诊断提供输入。

## 负载与实验步骤

请求来自调用方的 bf16_service 工作负载；本目录只提供插桩实现，控制文件和日志路径由调用方传入。

build.py 根据固定版本 vLLM 生成 overlay 和差分补丁。matrix_coverage/run.py 与 graph_runtime/run.py 选择插桩模式并采集数据，hooks.py 写入步骤和分配器记录。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/bf16_service/workloads.json)

| 文件 | 在实验中的作用 |
|---|---|
| [build.py](build.py) | 读取固定版本安装源码，生成本地覆盖、补丁和源码 hash。 |
| [hooks.py](hooks.py) | 真实形状、CPU/GPU 标记及分配器诊断钩子。 |
| [overlay/](overlay) | build.py 生成的原版/候选源码及进程局部加载入口。 |
| [source-manifest.json](source-manifest.json) 与本目录 patch | 构建时记录安装源码版本、hash 和修改差分。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/matrix_census --gpu 2
```

对应完整流程为 `pairdot`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python application/experiments/matrix_census/build.py
python tools/run_matrix_coverage_study.py --gpu 2 --diagnostics-only
```

## 输出与读取

数据由调用方保存，文件含义见 [README.md](../../../microarchitecture/experiments/matrix_coverage/runs/README.md)。本目录保留现行实现或分析入口。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

这是测量实现组件：build.py 和 hooks.py 为 matrix_coverage、graph_runtime 的采集添加标记；运行数据归实际启动采集的实验。

| 脚本入口 | 职责与输出 |
|---|---|
| [build.py](build.py) | 实现准备：基于指定版本源码生成本地覆盖和源码来源清单；不采集服务性能。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [hooks.py](hooks.py) | 矩阵形状及 CPU/GPU 标记采集钩子；数据随实际启动它的诊断实验保存。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

