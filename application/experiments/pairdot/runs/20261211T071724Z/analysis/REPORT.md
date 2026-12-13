# 单次矩阵乘融合：形状覆盖与端到端消融

本报告为修正后的继续实验：前一运行的组合阶段曾因PYTHONPATH覆盖未启用pairdot，已中止并标无效；仅复用其已完成且正确启用的baseline_before、lt_only、pairdot_only，共24个窗口，来源与原文见reference.json。真正组合3轮及恢复2轮重新测量，共20个新窗口。无效组合数据未纳入比较或累计。
## 问题和方法

前一轮完整混合负载诊断显示：GEMM占GPU kernel时间79.33%，gate/up占42.98%；旧M32/64融合只覆盖2.46%的全部kernel时间。于是优化对象转为更广泛的gate/up形状。新kernel不修改权重布局，以列映射在一次dot内计算gate/up，保留BF16投影舍入，再执行FP32 SiLU/multiply，输出BF16。

系统软件层将M作为不特化运行时整数；离线冻结16个形状锚点，按实际M最近锚点选择tile（同距离取较小值），不读取请求标签、答案或未来长度。32<=M<=2048使用融合，其余原GEMM回退；所有已选配置在服务warmup预编译，避免新形状触发首次编译。组合方案在其余线性路径使用旧cuBLASLt冻结分派，MLP上投影已由pairdot接管，不将两种收益简单相加。

真实9/13/19层三权重轮换，24种配置、16个M筛选，FP32参考投影舍入BF16后比较。独立11/17/23层、18个未参与筛选的形状及3种输入尺度，共162组数值检查最大NRMSE0.0002813；独立性能最差约0.9979倍，回退、CUDA Graph和Torch编译一致性通过。配置选择已冻结，未根据独立验证结果重新挑选。

## 正式无profiler服务消融

同一GPU2，原版2轮→仅cuBLASLt2轮→仅pairdot2轮→组合3轮→恢复2轮；所有阶段预算2048、BF16、prefix cache关闭，完整ShareGPT512固定16rps、输入106457/输出118431 token，decode1/32/64各固定256输入、384输出。主门槛仍为ShareGPT吞吐至少+3%、次负载退化不超过2%。分位数为逐轮分位数均值。

|负载|方案|token/s|相对前后原版吞吐|TPOT p95变化|三轮候选均高于所有对照*|
|---|---|---:|---:|---:|---|
|sharegpt512|lt_only|2925.6|-0.64%|+1.84%|False|
|sharegpt512|pairdot_only|2986.9|+1.44%|-10.24%|True|
|sharegpt512|combined|2992.1|+1.62%|-10.99%|True|
|decode1|lt_only|61.4|-0.40%|+0.41%|False|
|decode1|pairdot_only|61.6|-0.03%|+0.05%|False|
|decode1|combined|61.9|+0.47%|-0.47%|True|
|decode32|lt_only|1471.2|-1.65%|+1.22%|False|
|decode32|pairdot_only|1545.8|+3.33%|-3.57%|True|
|decode32|combined|1543.7|+3.20%|-3.24%|True|
|decode64|lt_only|2556.1|+0.14%|-0.33%|False|
|decode64|pairdot_only|2663.9|+4.36%|-4.33%|True|
|decode64|combined|2662.9|+4.32%|-4.49%|True|

*组合方案3轮，其余源码消融2轮。该列只表示本次窗口分离，不是总体统计保证。

组合性能门禁通过：False。默认启用：False。性能与质量分别判断，不从局部微基准直接推出主负载成功。

## 完整GSM8K与精度边界

|阶段|正确/1319|准确率|格式失败|截断|
|---|---:|---:|---:|---:|
|baseline_before|1193|90.45%|16|10|
|combined|1194|90.52%|13|7|
|baseline_after|1197|90.75%|10|6|

组合相对前后逐题均值差-0.08个百分点，条件配对bootstrap95%区间[-0.76,+0.61]。批处理本身可能改变浮点路径；区间不覆盖所有运行间变化，不能证明全部任务严格无损。

## 三层定位与机制

应用层：Qwen2MLP.forward接入有fake实现的CUDA custom op，保留模型数学边界与原权重。系统软件层：Triton近邻形状分派、warmup、动态M和cuBLASLt库算法消融；没有OS全局设置变化。微体系结构层：从两组dot改为一次成对dot，并比较tile、寄存器、共享内存与spill；独立局部结果验证了多个形状的加速，但不能将其全部归给单个资源指标。

编译分配的寄存器和共享内存并非实际occupancy；本轮未取得SM/DRAM硬件计数器。较快kernel也可能使用更多寄存器，例如新M32/64配置140寄存器/线程、61440B共享内存；不能宣称寄存器越少越快。

形式化讨论：令G=R_BF16(XWgᵀ)、U=R_BF16(XWuᵀ)，目标Y=R_BF16((float(G)×sigmoid(float(G)))×float(U))。列映射只改变同一dot中输出列的组织，不重排原权重存储，也不改变每列对应的输入/权重。掩码确保越界tile不写有效输出之外；原位参数不写入。FP32归约顺序与近似sigmoid仍可能导致位差，数值检查和GSM8K需单独报告。只讨论这些证明义务，未使用AI/SMT求解器，也未声称机器检查等价证明。

相关实现比较对象是vLLM0.10.1默认F.linear＋Inductor激活、已有cuBLASLt分派与旧双dot融合。Triton tile和epilogue融合属于成熟技术，本实验贡献范围是当前原生权重、舍入边界、动态形状和端到端证据链，不声称首次发明融合矩阵算法。

## 交付与复现

源码overlay、冻结routing、库算法表、pip/GPU/CPU配置、逐请求文本与usage、CPU/GPU遥测、各阶段原始/中间JSON和CSV均在run目录。正式44个性能窗口、6699条固定工作量请求，3957道质量题次；诊断与微基准不重复计入。共享安装及权重未修改，默认关闭。

现有Conda中先构建source_bf16_pairdot/build.py，再运行独立validate.py，最后GPU_INDEX=2 PORT=18884 python application/experiments/pairdot/run.py。根tools/run_matrix_coverage_study.py串行完成诊断、筛选、独立验证、消融、质量和汇总；需要已分配且空闲GPU、现有本地模型/数据。

![四方案端到端比较](results.png)
