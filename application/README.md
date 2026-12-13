# 应用层实验

应用层关注请求如何进入服务、调度如何组织工作，以及每个解码步有哪些可以简化的操作。容量与调度、采样、元数据准备、页表同步分别作为研究方向展开。矩阵与图执行相关目录承担跨层候选的服务验证。

## 研究方向与实验关系

| 研究方向 | 相关实验或实现 | 关系与当前结论 |
|---|---|---|
| 容量与调度 | baseline、load_sweep、kv_capacity、batch_scheduler、adaptive_scheduler、runtime_policies | 先定位容量压力，再研究静态预算和两版动态策略；两版动态策略均未达到综合目标 |
| 确定性采样 | source_sampler | 源码修改、差分与局部计时、服务对照属于同一候选的验证阶段；端到端收益不稳定 |
| 单 token 元数据 | source_decode_metadata | 独立的输入准备优化；完成 CPU 局部验证，GPU 集成待完成 |
| 页表增量同步 | source_block_table、runtime_policies | 状态差分、设备传输机制、服务对照共同验证一个候选；服务收益有限 |
| BF16 矩阵路径 | bf16_matrix、bf16_fusion、bf16_fusion_dynamic、pairdot、pairdot_holdout | 库算法与融合分别开发，融合经历修正与扩大覆盖，随后做消融和独立请求验证 |
| 图执行组合 | graph_modes | 在已冻结的矩阵候选上，评估图执行模式的独立贡献和组合效果 |

## 容量与调度：从负载拐点到两版动态策略

[baseline](experiments/baseline)建立初始基准。[load_sweep](experiments/load_sweep)随后扩大请求规模并扫描到达率，观察等待、延迟与抢占的变化。两次测量的请求数量不同，负载扫描重新测量锚点作为自身比较基准。

扫描发现的延迟突变引出了容量假设。[kv_capacity](experiments/kv_capacity)通过提高显存预算、再恢复原预算的对照，检验 KV 容量和抢占重算是否能解释突变。结果支持这一解释，后续研究采用无抢占的容量条件。

解除容量压力后，[batch_scheduler](experiments/batch_scheduler)比较不同固定 token 预算，观察 prefill 效率与 decode 等待之间的权衡。固定预算未表现出通用最优，因此继续探索按运行状态调节预算。

[adaptive_scheduler](experiments/adaptive_scheduler)包含两版策略。第一版根据实测步时估计成本并调整 prefill 预算；观察到吞吐与入场延迟退化后，第二版 balanced 加入压力条件和等待时间反馈，缓解过度限流。[runtime_policies](experiments/runtime_policies)提供固定预算与动态策略的多负载对照，第二版沿用开发负载进行修正验证。两版均未达到综合目标。

这里的静态预算档位是**并列对照条件**，两版动态策略是**针对同一问题的迭代**。runtime_policies 也被页表和 NUMA 实验使用，因为它们需要相同的服务协议。

## 确定性采样：局部快路径与完整服务验证

[source_sampler](experiments/source_sampler)在满足纯 greedy 等条件时，尝试直接在原 logits 上执行 argmax，减少整张 logits 的 FP32 扩宽。差分检查覆盖 dtype、边界输入和各类回退条件，局部计时评估操作本身，前后基线服务对照检查请求结果与实际收益。

这些实验承担同一候选的不同验证任务。局部结果支持快路径有效，但服务吞吐未形成稳定改善，候选未纳入最终组合。它与调度策略分别研究采样开销和工作组织。

## 单 token 元数据：验证范围停留在 CPU 局部

[source_decode_metadata](experiments/source_decode_metadata)研究所有请求各安排一个 token 时，是否可以简化行索引、累积长度和位置数组的构造。源码片段差分检查数值及 dtype，局部计时检查准备耗时。

当前完成了 700 组 CPU 差分，GPU 集成、完整服务和质量验证尚待开展。该候选独立于采样快路径，两者分别修改输入准备和输出选择。

## 页表增量同步：状态正确性、传输机制与服务效果

[source_block_table](experiments/source_block_table)跟踪 KV 页表的脏行，按实际变更提交 CPU→GPU 数据。首先通过真实类的状态机差分检查增量更新，再由微体系结构层的传输实验检验 H2D 次数和耗时，最后在 runtime_policies 的相同负载中比较服务效果。

这三部分分别回答“状态是否一致”“传输是否减少”和“服务是否获益”。传输实验覆盖多种更新模式，属于**机制对照**。服务实验中页表修改与动态策略分别启用，用于判断各自效果。当前服务收益有限，候选默认关闭。

设备实验见[页表传输验证](../microarchitecture/README.md#页表传输独立的机制验证方向)。

## BF16 矩阵路径：库算法与融合分别开发，再组合验证

[bf16_matrix](experiments/bf16_matrix)评估受精度约束的 cuBLASLt 算法分派，其服务接入位于[source_bf16_gemm](experiments/source_bf16_gemm)。它与投影/激活融合是**并列候选**，共享测量协议和精度边界。

融合方向从[source_bf16_fusion](experiments/source_bf16_fusion)及[bf16_fusion](experiments/bf16_fusion)开始。初版在少数矩阵形状上取得局部收益，但服务实验暴露了动态激活编译和形状覆盖限制。[source_bf16_fusion_dynamic](experiments/source_bf16_fusion_dynamic)及[bf16_fusion_dynamic](experiments/bf16_fusion_dynamic)针对前一个问题修正运行时参数的特化行为。修正缓解了退化，覆盖范围仍需另外研究。

[matrix_census](experiments/matrix_census)为真实形状与 CPU/GPU 标记提供采集支持。微体系结构层据此分析时间加权覆盖并开发扩大覆盖的 pairdot，实现位于[source_bf16_pairdot](experiments/source_bf16_pairdot)。

[pairdot](experiments/pairdot)依次测量原版、仅库算法、仅 pairdot、两者组合和恢复基线。这些阶段构成**消融对照**，用于评估独立贡献与组合效果。[pairdot_holdout](experiments/pairdot_holdout)在冻结配置后使用与开发请求不重叠的新请求和到达分布，承担**独立验证**。本阶段沿用已有质量评估，未新增完整 GSM8K 测量。

筛选与实现的依据见[微体系结构层矩阵研究](../microarchitecture/README.md#bf16-矩阵计算两个并列方向与融合迭代)，编译和库契约见[系统软件层](../system_software/README.md)。

## 图执行组合：冻结候选后的跨层检验

[graph_modes](experiments/graph_modes)使用“原版/应用优化 × 分段图/混合完整 decode 图”的交叉条件，并加入前后原版基线。这些是**并列实验条件**，用于计算图模式的独立贡献、对已有候选的增量及最终组合效果。

图提交与分配行为由系统软件层 graph_runtime 先行诊断。最终组合混合吞吐约提升 2.32%，主吞吐 3% 门槛未通过，候选默认关闭。详细质量和适用边界见研究报告（可选附加报告）。

运行命令见[复现说明](../README.md)，公共执行器的职责见[开发说明](../README.md)。
