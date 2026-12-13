# 矩阵路径 CPU/GPU 关联分析

解释输入准备、模型提交和结果回读的 CPU 墙钟区间与 GPU 活动如何重叠。

## 负载与实验步骤

使用 matrix_coverage 产生的独立短 CPU trace、步骤记录和完整 CUDA 分析结果。

实际入口是 microarchitecture/experiments/matrix_coverage/cpu_analysis.py。该目录说明本层的分析职责，输出归入采集实验同一次运行，避免重复维护数据。

## 输入与源码入口

本实验的输入构造或外部数据来源已在上文说明；随机状态、形状和实际版本由对应验证脚本及结果记录确定。

实际分析入口位于 [cpu_analysis.py](../../../microarchitecture/experiments/matrix_coverage/cpu_analysis.py)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python microarchitecture/experiments/matrix_coverage/cpu_analysis.py "$DIAGNOSTIC_RUN"
```

DIAGNOSTIC_RUN 指向 matrix_coverage 的一次已完成诊断；本目录承担本层机制说明，不独立采集，也不复制分析入口。

## 输出与读取

数据由调用方保存，文件含义见 [README.md](../../../microarchitecture/experiments/matrix_coverage/runs/README.md)。本目录保留现行实现或分析入口。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

这是跨层机制说明目录。实际 CPU/GPU 关联分析属于 matrix_coverage，代码与原始记录均归该采集实验；此目录不重复提供转发脚本或数据。

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

