# 系统软件层：CUDA Graph粒度与运行时成本

## 问题与可检验假设

在原版与当前成对矩阵融合版中，分段CUDA Graph的图回放、Attention直接调用和临时张量创建会重复经过host路径。假设完整decode图能减少这些提交与缓存分配请求；是否构成端到端瓶颈必须用无profiler原版/优化版双对照验证。

FULL_AND_PIECEWISE是vLLM0.10.1已有能力：当前FA2后端只对支持的uniform decode完整捕获，混合prefill保持分段，不符合捕获范围则直接执行。本实验研究执行配置与测量证据，不声称发明新的CUDA Graph。应用层pairdot源码和权重保持冻结。

## 四条件诊断

|应用与图模式|实际FULL/PIECEWISE/NONE步数|FULL/PIECEWISE每步图提交|缓存分配请求|设备分配|
|---|---|---|---:|---:|
|baseline|0/1046/98|-/29.0|189276|0|
|optimized|0/1095/94|-/29.0|190682|0|
|full_baseline|850/205/98|1.0/29.0|52051|0|
|full_optimized|885/222/95|1.0/29.0|49615|0|

分配请求来自PyTorch缓存分配器，不等于cudaMalloc。所有四条件在全负载期间设备分配/释放、OOM和重试增量为0。因此没有证据支持把驱动层内存申请作为本轮主瓶颈。FULL图把可用步骤的图提交29→1，并消除大量host分配请求。

无profiler形状普查中，原版PIECEWISE模型提交墙钟约2.56ms/步，FULL约0.24ms/步；优化版PIECEWISE约2.65ms/步，FULL约0.16ms/步。两类步骤的形状/阶段分布不同，属于诊断统计，不作配对的纯CPU计算量结论。短CPU trace和GPU-only trace分开，排除gpu_user_annotation重复事件；CPU墙钟仍包含GPU等待。实际API调用数通过GPU标记的correlation与runtime/driver调用关联，优先统计runtime避免重复。

## 源码候选及淘汰依据

抽取当前CUDAGraphWrapper.__call__，对比末次descriptor/entry缓存快路径。隔离harness以stub replay测量Python分派，检查模式不匹配、形状变化、debug地址变化、冷捕获和回放转换。实际形状序列下每次调用约节省43ns，按29片估计仅0.0013ms/步，远小于GPU步骤成本。因此该源码原型未安装、未加入端到端试验，不把stub数值当作GPU收益。原型要求entry映射不被外部清空，不能声称生产可直接替换。

## 无profiler正式端到端结果

原版前2轮→原版完整图2轮→优化版分段图2轮→优化版完整图3轮→原版恢复2轮。相同GPU、完整ShareGPT512固定16rps、decode1/32/64、BF16、2048预算、0.9显存预算、prefix cache关闭。请求/usage全部核对，图/分配诊断不计入正式性能。

|负载|对照|吞吐变化|TPOT p95变化|E2E p95变化|自身进程CPU时间变化|
|---|---|---:|---:|---:|---:|
|sharegpt512|original_full_vs_original|+0.89%|-1.58%|-1.71%|-0.37%|
|sharegpt512|optimized_full_vs_original|+2.32%|-11.23%|-9.38%|-2.83%|
|sharegpt512|full_increment_on_optimized|+0.80%|-2.29%|-2.37%|-1.65%|
|decode1|original_full_vs_original|+2.17%|-2.14%|-2.12%|-1.85%|
|decode1|optimized_full_vs_original|+2.16%|-2.11%|-2.12%|-2.18%|
|decode1|full_increment_on_optimized|+1.99%|-1.96%|-1.95%|-1.73%|
|decode32|original_full_vs_original|+2.43%|-2.71%|-2.36%|-2.90%|
|decode32|optimized_full_vs_original|+5.60%|-5.66%|-5.31%|-6.23%|
|decode32|full_increment_on_optimized|+2.18%|-2.53%|-2.14%|-2.36%|
|decode64|original_full_vs_original|+1.79%|-1.70%|-1.70%|-2.38%|
|decode64|optimized_full_vs_original|+5.66%|-5.40%|-5.32%|-5.18%|
|decode64|full_increment_on_optimized|+1.75%|-1.59%|-1.74%|-1.43%|

original_full_vs_original给出未改应用算法时的系统软件独立贡献；full_increment_on_optimized给出在冻结应用优化上的增量。optimized_full_vs_original是组合收益，不能全部归给图模式。CPU时间为共同自身PID的user+sys增量，跨全部线程；不包括已消失的短命进程，未采集CPU cycles。

## 完整GSM8K与精度

|阶段|正确/1319|准确率|格式失败|截断|
|---|---:|---:|---:|---:|
|baseline_before|1195|90.60%|14|9|
|original_full|1193|90.45%|15|11|
|optimized_full|1198|90.83%|10|6|
|baseline_after|1194|90.52%|17|12|

original_full相对前后原版逐题均值差-0.11个百分点，条件配对bootstrap95%区间[-0.61,+0.38]。

optimized_full相对前后原版逐题均值差+0.27个百分点，条件配对bootstrap95%区间[-0.45,+0.95]。

FP32/BF16计算规格与原权重不变不保证生成文本一致。完整图可能改变Attention launch参数与归约路径；准确率差区间只对记录答案条件化，不覆盖全部运行波动，不证明所有任务严格无损。优化分段图已有前轮GSM8K，本轮未额外重复测量，也不从不同轮答案直接推导图模式的精确质量差。

## 形式化讨论、边界和复现

正确性义务包括：descriptor与模式匹配、persistent输入地址稳定、每步输入/seq_lens/block_table更新先于同stream回放、输出弱引用在图pool中保持有效、未满足uniform/大小条件时回退。当前范围为单GPU同步、无adapter/speculative、Qwen2.5-7B BF16；依赖vLLM原生图机制，不声称已完成机器检查证明。实验阶段未使用AI/SMT求解器。

FA2完整捕获时GPU runner使用max_model_len预留安全范围；不能通过截断真实KV长度换取性能。当前kernel时间占比和CPU/GPU重叠均来自自身进程trace，不是SM利用率或实际DRAM流量，未更改硬件计数器权限。原版/优化版的矩阵、Attention和回读区间明细见summary.json。

正式44个窗口、6699条固定工作量请求、5276道GSM8K题次；四组诊断另计。共享安装、权重、OS、驱动与GPU时钟未修改。默认关闭，性能/质量边界按实测保留。源代码、原始/中间数据、pip/GPU配置、CLI和编译缓存路径均在对应run目录。

一键：现有Conda环境中`python tools/run_graph_runtime_study.py --gpu 2`；加--diagnostics-only只做诊断与源码候选筛选。逐步先matrix_census/build.py、graph_runtime/run.py、analyze.py、cache_probe.py，再graph_modes/run.py与本summarize.py。GPU需要已分配且空闲，出现同卡外部进程则停止自己的服务。

![系统软件独立与组合收益](results.png)

主负载3%吞吐门槛：原版完整图、应用优化上的完整图增量、组合方案均未通过；次负载吞吐未退化。该门槛预先固定，不用延迟或局部CPU数据替换。候选保持默认关闭。
