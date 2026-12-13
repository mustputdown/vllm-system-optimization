# cuBLASLt 原生绑定与冻结分派

提供显式 FP32 计算与归约约束的库接口，以及按矩阵形状分派的运行时。

## 负载与实验步骤

输入为共享 cuBLASLt 冻结表、BF16 张量及模型权重。算法校准数据由微体系结构层 bf16_gemm 产生。

lt.py 封装原生库接口，runtime.py 恢复算法、管理 workspace 并执行回退。本目录被 source_bf16_gemm 调用；校准和服务由关联实验启动。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [tuning.json](../../../data/calibration/bf16_cublaslt/tuning.json)

| 文件 | 在实验中的作用 |
|---|---|
| [lt.py](lt.py) | cuBLASLt 接口、描述符、算法查询和计算约束绑定。 |
| [runtime.py](runtime.py) | 候选运行时、启用条件、预热、分派与回退。 |

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python tools/run_bf16_matrix_study.py --gpu 2
```

## 输出与读取

数据由调用方保存，文件含义见 [README.md](../../../microarchitecture/experiments/bf16_gemm/runs/README.md)。本目录保留现行实现或分析入口。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

这是实现组件目录：lt.py 提供库绑定，runtime.py 提供冻结算法调用；校准采集归 bf16_gemm，服务验证归 bf16_matrix。此处不创建虚构的独立运行。

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [runtime.py](runtime.py) | 该优化的运行时接入与条件分派；由本目录 build.py 生成的覆盖代码调用。 |
| [lt.py](lt.py) | cuBLASLt 原生绑定、算法属性和精度约束接口；供本层运行时与微基准调用。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

