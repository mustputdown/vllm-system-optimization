# Decode 定位结果

此目录仅保存混合负载诊断采样；请求延迟包含 profiler 和 trace 导出开销，不作为性能结果。


## GPU 时间线

忙碌比例是首个到最后一个 GPU kernel 之间的 kernel 区间并集占比，不是硬件 SM 利用率；类别比例是 kernel 时长总和占比，重叠时段没有去重。CUDA Graph 中 CPU aten 事件无法代表全部 GPU 运算。

| 批量 | GPU kernel span ms | Kernel 忙碌比例 | GEMM/GEMV 时间占比 | Attention 时间占比 | 最大 kernel 间隙 ms |
|---:|---:|---:|---:|---:|---:|
| mixed16 | 3025.6 | 93.1% | 80.8% | 15.6% | 2.120 |

局限：未采集 SM/DRAM 硬件计数器；高 GPU 忙碌比例和 GEMM 耗时主导不能单独证明纯算力受限。低批量 GEMM 算术强度较低，权重搬运和并行度是候选原因；微基准缓存与整模型不同，不能把估计有效权重带宽当作实际 DRAM 带宽。
