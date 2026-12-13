# 微体系结构层实验

本层通过 GPU 时间线、真实矩阵形状、微基准和传输实验解释性能机制。Decode 分析为矩阵与精度方向提供定位依据；页表传输则独立研究状态更新与 H2D 提交的关系。

## 研究方向与实验关系

| 研究方向 | 相关目录或脚本 | 实验关系 |
|---|---|---|
| Decode 瓶颈定位 | decode_profile | 批量条件并列测量，时间线与设备校准共同解释瓶颈 |
| BF16 库算法与布局 | bf16_gemm 的 screen、precision、lt_probe、autotune | 比较候选后检查归约精度，限定可用算法并冻结表，交给服务验证 |
| 投影与激活融合 | bf16_gemm 的 fusion_screen、fusion_ablation；matrix_coverage | 初版局部筛选与机制消融之后，针对覆盖限制开发 pairdot |
| 精度与后端 | decode_profile 中精度和 Marlin 微基准 | 并列比较不同实现，解释上层速度与质量权衡 |
| 页表传输 | block_table_transfer | 更新模式与请求规模为并列条件，机制结果交由完整服务验证 |

## Decode 定位：为后续实验提供依据

应用层容量对照解除抢占后，decode 延迟仍值得研究。[decode_profile](experiments/decode_profile)在固定输入输出工作量下比较不同并发批量，分别采集无 profiler 性能和独立 CPU/CUDA 时间线，再做设备拷贝及代表性 BF16 GEMM 校准。

并发档位是**并列测量条件**。时间线用于判断时间落在什么 kernel、GPU 忙碌区间和空隙，校准帮助解释带宽与计算规模。纯 decode 和混合请求采样承担不同诊断任务。

这些结果为矩阵实现和精度后端的实验提供动机。硬件计数器未取得，带宽和算术强度估算按模型解释。

## BF16 矩阵计算：两个并列方向与融合迭代

[bf16_gemm](experiments/bf16_gemm)围绕相同真实权重，分别研究库算法与布局、投影与激活融合。二者是**并列候选方向**，后续在服务中做独立及组合评估。

### 库算法与布局：筛选后补上精度约束

screen.py 先比较原生/转置布局与 cuBLAS/cuBLASLt 组合。precision.py 和 lt_probe.py 随后检查实际归约精度，发现仅设置 PyTorch 开关不足以保证所有路径满足同样的误差约束，因此排除不符合规格的实现。

autotune.py 在原生布局和明确归约约束下离线筛选算法。独立权重层检查用于验证冻结选择，应用层 bf16_matrix 检查服务效果。混合服务未出现预期收益后，追加固定并发和独立 profiling，检验形状命中率不足这一解释。

这里包含**并列候选筛选、约束修正、独立检查和解释性追加实验**。受控并发结果只回答追加假设，主负载结论仍由原服务实验判断。

### 融合：从少数形状到时间加权覆盖

fusion_screen.py 筛选初版投影/激活融合，fusion_ablation.py 通过相同 dot 循环的拆分与融合对照，检验减少中间搬运的局部价值。它们分别承担**开发筛选与机制消融**。

初版服务实验暴露动态编译和覆盖限制。系统软件层先修正动态激活的特化行为；本层的[matrix_coverage](experiments/matrix_coverage)则借助应用层 matrix_census，采集真实矩阵行数和 CPU/GPU 标记，分析不同形状占用的时间。它同时比较形状普查与 profiler 采样分布，检查采集扰动。

基于这些覆盖结果，pairdot_screen.py 开发扩大形状覆盖的单次 dot 融合。tile 配置是**并列开发候选**；初版融合、编译修正、真实覆盖分析和 pairdot 构成**同一优化点的连续探索**。独立层、新矩阵形状与输入尺度的检查用于检验冻结候选，完整服务再分别比较库算法、pairdot 及两者组合，最后用独立请求验证。

对应服务阶段见[应用层矩阵路径](../application/README.md#bf16-矩阵路径库算法与融合分别开发再组合验证)，编译约束见[系统软件层](../system_software/README.md#融合编译先确认语义再修正动态行为)。

## 精度与后端比较：并列实现的机制解释

decode_profile 中的 precision_microbench.py 和 marlin_microbench.py 对 BF16、FP8 与 Marlin 路径进行局部校准。这些是**不同精度及后端的并列比较**，与保持 BF16 边界的库算法和融合实验分别讨论。

完整服务和 GSM8K 由系统软件层 linear_precision 评估。FP8 质量退化又引出了逐通道尺度探索。局部误差和速度结果帮助解释实现差异，是否采用由服务收益与质量结果共同决定。研究过程见[系统软件层精度方向](../system_software/README.md#精度与量化先并列比较再探索尺度修正)。

## 页表传输：独立的机制验证方向

[block_table_transfer](experiments/block_table_transfer)使用真实原版与补丁 BlockTable 类，比较无变更、周期性全行变更和逐步单行变更，并覆盖不同请求规模。这些是**同一增量同步机制的并列工作条件**。

同步后比较设备内容检查状态一致性，wall/CUDA event 测量检查耗时，独立 trace 统计 H2D 条数。它们从不同角度验证一个候选。完整服务收益由应用层 runtime_policies 另行测量，当前结果显示机制有效但服务收益有限。

该方向与矩阵计算分别研究传输更新和 GPU 运算。源码及服务关系见[应用层页表研究](../application/README.md#页表增量同步状态正确性传输机制与服务效果)。

## 查看和运行

[复现说明](../README.md)给出串行入口。微基准负责机制和候选筛选，正式端到端结果及质量边界见研究报告（可选附加报告）。
