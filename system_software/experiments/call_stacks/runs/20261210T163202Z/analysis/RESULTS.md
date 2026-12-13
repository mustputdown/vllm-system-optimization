# 调用栈与应用源码补充分析

## 结论与范围

系统软件层需要调用栈证据，但火焰图不是某一层专属的工具。它能连接应用代码、Python/PyTorch运行时和系统库；本轮Python采样**没有原生C++或内核栈**，不能据此定位内核调度、锁竞争、CPU cache miss或DRAM带宽。

运行目录为`本目录`。GPU2上Qwen2.5-7B、vLLM0.10.1、BF16、KV预算.9、token预算2048，原512条ShareGPT、16 req/s；20条预热后，running=91触发49Hz/20秒Python nonblocking采样。512条全部成功，输入/输出token长度全部匹配，采样窗口每秒观测running=102–159、waiting=0，无抢占。它是独立诊断，不加入已有正式性能收益计算。

## 栈样本说明了什么

| 观测 | 样本数量 | 合适的解释 |
|---|---:|---|
| 全部有效线程栈 | 1104 | 多进程/线程观测总和，不是CPU周期或时间单位 |
| EngineCore | 924 | 后续比例仅使用本进程观测作分母 |
| execute_model:1733叶帧 | 837，EngineCore的90.6% | 停留在sampled_token_ids.tolist()调用点 |
| _prepare_inputs整体inclusive | 16，EngineCore的1.73% | 输入准备存在开销，但本轮不是主要停留路径 |
| schedule整体inclusive | 15，EngineCore的1.62% | 尚无证据支持优先重写整个调度器 |
| API进程 | 180 | 含运行时边界帧，不能全部归为有效计算 |
| model_dump_json | 8，API的4.44% | 序列化可观察到，但不足以认定当前主瓶颈 |
| process_outputs | 3，API的1.67% | 不支持把增量解码判定为主因 |

完整调用链为EngineCore.step→executor.execute_model→UniProcExecutor.collective_rpc→GPUModelRunner.execute_model→sampled_token_ids.tolist()。源码在该段明确标注“GPU -> CPU Sync happens here”。同步入口可能把此前异步GPU工作等待计到调用点，因此不能把837样本解释为“Python列表转换消耗90.6%的CPU”或“删掉tolist可获得10倍加速”。和已有GPU活动区间覆盖约93%、矩阵路径约81%的独立混合trace合看，当前更符合GPU执行主导、CPU在结果读取点等待的解释；两次不同窗口不混成严格时间分解。

采样记录Errors=103，nonblocking读栈错误可能产生偏差；未取得原生栈，尚不能把该调用点的等待、传输和Python转换精确拆分。GPU等待量也不能由Python样本数直接计算。火焰图横向宽度为样本数量，纵向为调用深度，不是时间顺序。

## 新源码候选与优先级

| 对象 | 方法 | 当前证据与优先级 |
|---|---|---|
| execute_model结果回读与EngineCore执行链 | 分析能否把不依赖当前输出的CPU调度/元数据工作前移或重叠，保留依赖边界 | 最值得继续研究的CPU/GPU衔接点；不是已验证有收益。单卡uni executor同步返回，max_concurrent_batches=1；改成async不能只改一个tolist或开关 |
| _prepare_inputs单token批次 | 复用identity索引与cumsum视图，直接复制位置，省repeat/cumsum临时数组 | 已产出本地源码patch，700组CPU片段差分通过；预计局部收益小，未运行GPU集成和端到端对照 |
| BlockTable.commit_block_table | 研究dirty行/有效列更新，减少每步重复H2D | 源码确实每步复制前num_reqs完整行，现有只有4个叶样本；需要先量化传输与CPU脏标记成本，不能凭冗余就判有收益 |
| 输出序列化/增量解码 | 保持流式语义时减少对象构造或复用不变字段 | 本负载观测少，降低优先级；不能靠减少输出token或推迟首token制造收益 |
| 现有greedy采样器快路径 | 避免无用FP32 logits副本 | 已有324项差分与A/B/A；局部成立，整模型无稳定改善，维持原结论 |

新候选位于`application/experiments/source_decode_metadata/`，补丁、源hash、原版/修改版文件、验证脚本、原始微基准与适用范围均已保存。局部约节省数微秒到十余微秒，不能解释当前几十毫秒生成步长，更不能报告为已实现的服务加速。原版安装文件未改动，补丁默认关闭。

vLLM0.10.1已有实验性AsyncScheduler，但单卡uni executor的同步调用链和默认max_concurrent_batches=1是本机路径的实际约束。多进程executor已有future/batch queue支持；下一步应把上游异步机制当对照，区分进程模型变化、调度重叠和本地源码改动的收益，不能把调用现成功能冒称新算法。

## 下一步验证设计

1. 在原混合负载与小batch decode各补一次短窗口，配合CPU线程时间与CUDA时间线核验同步点、GPU空隙和调度位置；若原生栈采样不可用，明确保留限制，不改全局ptrace/perf配置。
2. 首先计算可重叠CPU区间的上界与真实GPU空隙，区分“等待GPU”与“GPU空等CPU”。只有后者或可观的串行CPU间隙才支持调度重叠优化；必要的GPU计算不因CPU异步而消失。
3. 若存在足够空间，再设计进程局部源码实现；处理EOS/max_tokens、取消、stop strings、抢占、请求加入退出、随机生成器、错误传播，保证不能读取未完成D2H结果或复用仍在使用的pinned buffer。
4. 成熟候选用同卡无profiler A/B/A、固定工作量和质量验证；以收益超出基线漂移、token长度与错误数不变为门禁。单token元数据小补丁可作为低成本备选，未获端到端收益就保留为负结果。

工具原始说明：https://github.com/benfred/py-spy 。所有采样只针对本实验进程子树，结束后GPU2已恢复1MiB/0%，没有修改宿主机配置或共享软件安装。
