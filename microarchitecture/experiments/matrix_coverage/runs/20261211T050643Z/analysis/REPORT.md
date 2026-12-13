# 混合负载：真实矩阵形状与时间加权覆盖

## 结论

原版完整512请求CUDA诊断中，矩阵路径占kernel时间79.33%，上投影占42.98%，下投影占21.98%。原融合覆盖M32/64，占步骤9.19%，但仅占上投影时间5.73%、全部kernel时间2.46%。

在固定执行序列、其他成本不变的Amdahl模型下，即使完全消掉这部分，kernel总工作时间的理想加速也仅约2.53%；这不是端到端严格上界，因为到达时刻、批量和排队会变化。若局部仅快8%，按此模型总体kernel时间收益约0.18%，与既有混合负载未出现稳定收益相容。

下一步的对象是更广泛的上投影形状和计算组织，而不是仅扩大固定32/64负载的测量次数。新pairdot原型由同一dot计算成对gate/up列，保留BF16投影舍入、原权重布局、运行时M；其独立筛选和服务消融另存，不能从本诊断直接宣称端到端收益。

## 测量与归因方法

本轮是诊断，不计入任何正式性能提升。沿用同一完整ShareGPT512、16rps固定到达时刻与106457输入/118431输出token；原版和旧融合候选各做一次无profiler形状普查、一次全负载CUDA-only trace，再做独立短CPU混合trace。短trace在停止接纳后导出，样本长度另记。

实际M来自GPUModelRunner.execute_model在CUDA Graph padding与DP padding后的num_input_tokens，prefill/decode来自worker真实请求状态；lm_head的M来自真实sample_hidden_states。四个stream有序GPU标记将每步、模型和结果处理边界关联，CUDA Graph内部kernels也可归因。

Qwen 28层的QKV/O/gate-up/down顺序及固定N/K由当前源码和权重形状给出。只有每步恰好112个主矩阵kernel且融合位置校验通过时才分配角色；split-K reduce附着于前一个主矩阵调用，不当作另一次GEMM。两组所有步骤均通过校验。初版解析未归因数据保留，原始trace未修改。

|实现|真实GPU步骤|未归因步骤|GPU kernel区间覆盖率|融合形状占全部kernel时间|
|---|---:|---:|---:|---:|
|baseline|1142|0|92.13%|2.46%|
|fusion|1136|0|92.20%|2.33%|

GPU覆盖率是kernel区间并集占时间跨度的比例，不是SM利用率。kernel分类时间使用总和；共享内存/寄存器为编译资源，不是硬件计数器。

## 原版矩阵角色与形状范围

|矩阵角色|GPU时间s|占全部kernel时间|
|---|---:|---:|
|qkv|2.150|5.72%|
|attention_out|1.696|4.51%|
|gate_up|16.159|42.98%|
|down|8.262|21.98%|
|lm_head|1.559|4.15%|

|上投影M范围|GPU时间s|占上投影时间|
|---|---:|---:|
|1-64|3.170|19.62%|
|65-128|1.920|11.88%|
|129-256|4.262|26.37%|
|257-512|2.201|13.62%|
|513-1024|2.470|15.29%|
|1025-2048|2.137|13.22%|

## CPU与GPU衔接

|实现|回读CPU墙钟ms|其中与GPU kernel重叠|模型提交CPU墙钟均值ms|
|---|---:|---:|---:|
|baseline|2306.0|97.86%|5.945|
|fusion|2313.4|98.91%|5.874|

只统计CPU user_annotation，排除Kineto派生的gpu_user_annotation同名事件，避免重复计数。回读区间与GPU活动高度重叠支持依赖等待解释，不能把.tolist停留解释为Python转换占据同样比例的CPU计算，也不能精确把非重叠时间全部算成CPU工作。完整API与空隙统计见cpu-analysis.json。

## 采集扰动与结论边界

|实现|精确M分布TV距离|M区间分布TV距离|诊断采集时长变化|重加权融合成本/无profiler普查时长|
|---|---:|---:|---:|---:|
|baseline|16.71%|2.23%|+1.33%|2.21%|
|fusion|15.12%|2.37%|+0.88%|2.34%|

到达与输出工作量相同，profile仍会改变调度批量。精确M分布有明显变化，不能把profile直方图冒称未采样原版的精确分布。重加权仅对精确M/stage/CG相同的支持集使用测得成本，缺失支持数量完整报告；主要结论是旧融合覆盖成本很小，而非某个形状比例具有无限精度。

## 复现与交付

现有Conda Python中先执行application/experiments/matrix_census/build.py，再GPU_INDEX=2 PORT=18886 python microarchitecture/experiments/matrix_coverage/run.py。该诊断只读全局设置，overlay仅对子进程生效；真实形状、四标记trace、CPU scope、请求输出、usage、GPU遥测、版本与源码快照均在run目录。之后依次运行analyze.py、cpu_analysis.py、summarize.py。根目录tools/run_matrix_coverage_study.py提供串行入口。

形式化讨论：标记与模型工作在同一有序CUDA stream上；假设单GPU、非speculative、无adapter、固定Qwen层结构。每步marker数量/顺序及矩阵数量守恒提供归因校验，不是浮点算法等价的机器证明。没有使用AI/SMT求解器或修改OS、驱动、时钟、共享库。后续源码优化必须独立数值、端到端与任务质量验证。

![矩阵耗时分解](coverage.png)
