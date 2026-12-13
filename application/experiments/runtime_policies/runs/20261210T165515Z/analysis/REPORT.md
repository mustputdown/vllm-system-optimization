# 通用源码、动态资源分配与跨层验证

## 方法与提交范围

两类应用源码干预分别测量：BlockTable脏行冗余传输消除；基于历史步时和当前decode状态的动态prefill预算及稳定decode优先。后者不读取workload标签、未来长度或答案。三种固定负载、每种两轮，原版前后对照与512/2048/4096静态预算同时保留。35ms是软控制目标，不是已证明SLO。

## 多负载相对变化

相对各负载前后原版基线均值；负的时延变化表示下降。

|层|策略|负载|吞吐变化|TTFT p95变化|TPOT p95变化|E2E p95变化|
|---|---|---|---:|---:|---:|---:|
|application|dirty_rows|sharegpt128|+0.23%|+0.72%|-0.49%|-0.34%|
|application|static_512|sharegpt128|+0.16%|+13.00%|-1.51%|-0.44%|
|application|static_4096|sharegpt128|+0.03%|-1.04%|-0.20%|-0.06%|
|application|adaptive|sharegpt128|-0.50%|+107.37%|-2.74%|+0.20%|
|system_software|numa_local|sharegpt128|-0.14%|+0.34%|+0.65%|+0.27%|
|application|dirty_rows|decode64|+0.15%|-0.29%|+0.22%|-0.20%|
|application|static_512|decode64|-2.42%|+12.00%|-1.83%|+2.13%|
|application|static_4096|decode64|+0.48%|-2.74%|-1.62%|-0.47%|
|application|adaptive|decode64|-8.62%|+57.76%|-3.36%|+8.70%|
|system_software|numa_local|decode64|-0.25%|-0.18%|+0.44%|+0.25%|
|application|dirty_rows|phase_shift96|+0.07%|+0.07%|-0.28%|-0.15%|
|application|static_512|phase_shift96|-7.90%|+34.09%|-16.26%|+2.87%|
|application|static_4096|phase_shift96|+1.57%|-0.85%|-0.08%|+0.24%|
|application|adaptive|phase_shift96|-23.50%|+126.23%|-52.80%|+26.71%|
|system_software|numa_local|phase_shift96|+0.09%|-0.14%|-0.25%|-0.14%|
|application_v2|adaptive_balanced|sharegpt128|-0.03%|+37.12%|-0.19%|-0.05%|
|application_v2|adaptive_balanced|decode64|+0.18%|-2.55%|-1.06%|-0.17%|
|application_v2|adaptive_balanced|phase_shift96|-5.59%|+28.78%|+1.69%|+0.64%|

## 完整GSM8K质量验证

|实现|正确/总数|准确率|相对基线百分点|差值95%区间（百分点）|格式失败|截断|
|---|---:|---:|---:|---|---:|---:|
|baseline|1195/1319|90.60%|+0.00|[0.00, 0.00]|12|8|
|dirty_rows|1190/1319|90.22%|-0.38|[-1.06, 0.30]|15|10|
|adaptive_balanced|1188/1319|90.07%|-0.53|[-1.36, 0.23]|12|7|

同一题目配对bootstrap10000次，seed20261210。未检测到下降不等于严格无损；调度可改变batch浮点路径。区间基于题目重采样，不覆盖全部运行间漂移。任务质量不由token长度检查或随机张量误差替代。

## GPU传输机制

独立64步Torch trace，原版HtoD 64 次，脏行版 4 次。该受控窗口每16步变更一次所有行；无变更期间省去传输，设备table内容校验一致。完整微基准包含1/32/128/256行和三种变更模式，所有原始时间与计数在measurements.json。局部省时不视为完整服务加速。

## 形式化讨论

对BlockTable，以脏区D覆盖所有未同步CPU变更作为归纳不变量。API写入把行加入D；commit复制D与活跃前缀交集，保留未激活后缀，保证活跃前缀两端一致；clear同时清零两端。依赖原版同步单流与CPU缓冲生命周期；绕过API修改view的插件需回退，未证明任意异步写安全。

动态控制器维持活跃decode数n_d≤budget≤H，仍调用原版KV/上下文/终止检查。原型只验证同步单GPU文本；不证明持续过载下全局无饥饿、严格35ms尾延迟或全局资源最优。实验未使用形式化求解器或在线AI，复现不需要外部模型服务。

## 相关工作与有效性边界

[Sarathi-Serve](https://arxiv.org/abs/2403.02310)研究分块prefill与decode共批的吞吐/时延权衡；[P-PAS](https://arxiv.org/abs/2608.15171)已有压力驱动动态token预算。因此不把动态预算思想宣称为本项目首创，贡献是可审计实现、因果反馈、多负载与跨层实测。模型、GPU、负载不同，不将论文倍数与本机数字直接比较。

共享机器仍可能有CPU、内存、PCIe竞争；5秒GPU遥测和前后基线不能提供独占保证。一次与本项目NUMA校准重叠的先导基线已整组排除，正式GPU实验串行。NUMA亲和性只改变自身服务，未写全局配置；实际页位置以numa_maps为准。驱动RmProfilingAdminOnly=1，未取得SM/DRAM计数器；GPU活动trace与CUDA event不冒称硬件PMU数据。

原始/中间数据来源：
- application: `/HDD/users/fengangran/hw/system_optimizer/application/experiments/runtime_policies/runs/20261210T165515Z`
- numa: `/HDD/users/fengangran/hw/system_optimizer/system_software/experiments/numa_vllm/runs/20261210T171520Z`
- micro: `/HDD/users/fengangran/hw/system_optimizer/microarchitecture/experiments/block_table_transfer/runs/20261210T171517Z`
- quality: `/HDD/users/fengangran/hw/system_optimizer/application/experiments/runtime_policies/runs/quality/20261210T172016Z`
- balanced: `/HDD/users/fengangran/hw/system_optimizer/application/experiments/runtime_policies/runs/balanced/20261210T171012Z`

## 系统软件源码补充与总工作量

新增正式性能窗口78个，固定工作量请求7488条；独立质量题次7914。不含预热、profile、失败/排除先导组或复用的历史reference。

FP8逐通道源码完整结果：[20261210T172822Z](../../../../../../system_software/experiments/source_channel_fp8/runs/20261210T172822Z/analysis/channel-summary.json)；原始分组/质量数据已并入summary.json。新源码与上游FP8 kernel的贡献分别讨论，未把上游速度归于逐通道补丁。
