# 真实权重 BF16 矩阵筛选

研究库、布局、归约精度与投影/激活融合，并输出可用于服务验证的冻结候选。

## 负载与实验步骤

从模型读取真实权重，轮换多份权重扩大工作集；构造不同 M 的 BF16 激活，CUDA Graph replay 计时，FP32 禁 TF32 计算作误差参考。

screen.py 比较库和布局，precision.py 与 lt_probe.py 检查归约，autotune.py 冻结算法；fusion_screen.py 筛选融合，fusion_ablation.py 以相同 dot 循环检查融合机制；profile_service.py 单独验证并发服务解释。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [tuning.json](../../../data/calibration/bf16_cublaslt/tuning.json)

| 文件 | 在实验中的作用 |
|---|---|
| [analyze_launches.py](analyze_launches.py) | 从 trace 提取 launch 资源元数据。 |
| [autotune.py](autotune.py) | 按既定精度和收益条件校准算法，并更新共享冻结表。 |
| [compiler_variants.py](../../../system_software/experiments/bf16_fusion/analyze.py) | 对照正式窗口与编译缓存，识别新增编译变体。 |
| [fusion_ablation.py](fusion_ablation.py) | 保持 dot 循环一致的拆分/融合机制消融。 |
| [fusion_screen.py](fusion_screen.py) | 初版融合的局部配置筛选。 |
| [lt_probe.py](lt_probe.py) | 显式限定 cuBLASLt 归约并检查算法属性和误差。 |
| [precision.py](precision.py) | 区分最终 BF16 舍入与中间低精度归约。 |
| [profile_service.py](profile_service.py) | 无 profiler 的受控并发对照及独立服务 trace。 |
| [screen.py](screen.py) | 真实权重下的库/布局候选筛选。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py microarchitecture/bf16_gemm --gpu 2
```

对应完整流程为 `bf16-matrix`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 python microarchitecture/experiments/bf16_gemm/screen.py
GPU_INDEX=2 python microarchitecture/experiments/bf16_gemm/precision.py
GPU_INDEX=2 python microarchitecture/experiments/bf16_gemm/lt_probe.py
GPU_INDEX=2 python microarchitecture/experiments/bf16_gemm/autotune.py
```

autotune.py 会更新共享 cuBLASLt 表；新表的后续服务和组合效果需要重新验证。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze_launches.py](analyze_launches.py) | GPU launch 分析：从原始 trace 提取 grid、寄存器、共享内存与 kernel 耗时；不宣称硬件计数器测量。 |
| [autotune.py](autotune.py) | 库算法开发采集：在约束的精度、形状与版本下筛选冻结算法表。 |
| [fusion_ablation.py](fusion_ablation.py) | 融合消融采集：相同 dot 循环下交替测量拆分与融合，记录成对耗时及误差。 |
| [fusion_screen.py](fusion_screen.py) | 融合开发采集：比较矩阵配置与编译激活语义，保存筛选结果。 |
| [lt_probe.py](lt_probe.py) | cuBLASLt 配置与误差诊断采集，保存当前库行为。 |
| [precision.py](precision.py) | 精度采集：在不同 BLAS/归约设置下比较真实权重输出与 FP32 参考。 |
| [profile_service.py](profile_service.py) | 受控服务诊断采集：保存无 profiler 性能与独立 CUDA trace，二者分开计量。 |
| [screen.py](screen.py) | 矩阵开发采集：对真实权重形状进行候选计时和误差筛选。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

