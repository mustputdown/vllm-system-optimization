# 环境与配置清单

机器可读配置：[environment.json](environment.json)。完整历史Python包：[requirements-measured.txt](requirements-measured.txt)，复制自最终正式run的pip-freeze.txt，保留精确版本而非按当前最新版猜测依赖。

|项目|测量环境/最终配置|
|---|---|
|CPU|Intel Xeon Gold 5418Y，2 socket，48物理核/96线程，2 NUMA节点|
|GPU|每次单张NVIDIA GeForce RTX 4090（24GB级），多用户共享服务器|
|驱动/CUDA|570.211.01；nvidia-smi报告CUDA支持12.8，不代表额外安装的nvcc版本|
|框架|vLLM0.10.1、Torch2.7.1+cu128、Triton3.3.1、Transformers4.55.4|
|Python|现有Conda system_optimizer；准确解释器版本记录于environment.json|
|模型|项目.cache/models/Qwen2.5-7B-Instruct，BF16，原生权重不量化/重排|
|服务|max_model_len4096，gpu_memory_utilization0.9，max_num_batched_tokens2048，关闭prefix cache|
|图模式|对照PIECEWISE；候选FULL_AND_PIECEWISE，仅受支持uniform decode完整捕获|
|应用配置|source_bf16_pairdot/routing.json；16锚点9配置，M32..2048，近邻平局选小锚点|
|库配置|data/calibration/bf16_cublaslt/tuning.json；版本/设备绑定的冻结算法表|
|性能|固定请求与输出；temperature0、ignore_eos=true、客户端seed20261210，无profiler|
|质量|GSM8K1319题，temperature0、seed20261209、max_tokens512、并发64|
|全局权限边界|未更改sysctl、perf权限、驱动、共享库或时钟；PMU缺失明确保留|

原始硬件与执行证据位于[最终run](../application/experiments/graph_modes/runs/20261211T091537Z)中的 raw/gpu-before.txt、raw/cpu.txt、raw/topology.txt、raw/pip-freeze.txt，及 raw/各phase/server-command.json。全局与当前状态可能变化，不能用今天的空闲状态替代当时测量证据。

## 安装与迁移

本项目已经在现有Conda环境运行验证，未验证从空白机器一键重建环境。建议首先使用现有环境复现；需要新环境时按Python主次版本与完整版本清单安装，Torch CUDA wheel源、驱动兼容、vLLM本地构建/二进制兼容需单独确认。requirements-measured.txt是实测环境清单，不是已测试的跨机器安装器。

模型权重和原始ShareGPT体积较大，提交包可单独附存储位置/获取说明，但不能省略复现所需的固定token请求与hash。算法表含cuBLASLt opaque配置，仅适用于匹配环境；硬件/库变化必须重新筛选并重新验证，不能直接恢复为等价结果。

项目根路径由当前脚本的__file__推导，但历史JSON中保留了当时绝对路径以供溯源。迁移时运行当前tools入口产生新run；使用现行代码入口执行实验。原始绝对路径不可访问时，按各实验 runs/README.md 的相对路径定位数据。

## 执行依赖边界

实验运行没有调用外部 AI API 或形式化求解器，不需要 API 密钥。被测模型及其推理依赖见上表。现有形式化规格是条件化论证，没有求解器执行结果或机器证明证书。
