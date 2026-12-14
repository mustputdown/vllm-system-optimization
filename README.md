# vLLM 分层性能优化实验

在固定模型和工作负载下，研究应用层、系统软件层和微体系结构层对 vLLM 推理吞吐、延迟与输出质量的影响。

LLM 服务的瓶颈涉及请求调度、CPU/GPU 衔接、数学库、图执行与 GPU kernel。项目通过测量和对照实验定位瓶颈，验证优化机制，并观察局部收益能否转化为端到端收益。

## 研究范围

| 层次 | 研究内容 | 代码入口 |
|---|---|---|
| 应用层 | 调度预算、采样、元数据、服务对照与独立请求验证 | [application](application/README.md) |
| 系统软件层 | NUMA、cuBLASLt、编译与 CUDA Graph 运行时 | [system_software](system_software/README.md) |
| 微体系结构层 | GPU 时间线、矩阵形状、计算融合与数据传输 | [microarchitecture](microarchitecture/README.md) |

优化所属层次与验证范围分别描述。例如，矩阵融合需要同时经过 kernel 数值验证和完整服务测试。

## 实验流程

```mermaid
flowchart LR
    A[固定环境与工作负载] --> B[测量基线]
    B --> C[分析瓶颈]
    C --> D[实现优化]
    D --> E[数值与机制验证]
    E --> F[端到端性能和质量]
    F --> G[独立请求验证与跨层消融]
```

各阶段固定模型、输入、输出工作量和精度约束，采用优化前后基线检查运行漂移。诊断使用的 profiler 与正式性能测量分别执行。性能门槛由实验计划定义。

## 环境与快速开始

已测环境为 Qwen2.5-7B-Instruct、vLLM 0.10.1、PyTorch 2.7.1+cu128 和 RTX 4090。源码覆盖依赖该 vLLM 版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

上述命令安装项目声明的依赖。CUDA、驱动与 PyTorch 的匹配方式见[环境记录](environment/README.md)。全新环境安装尚待验证。

模型默认位于 `.cache/models/Qwen2.5-7B-Instruct/`，服务实验可用 `VLLM_MODEL_PATH` 指定模型目录。共享数据的使用范围见[数据说明](data/README.md)，准备步骤见下文“三层实验复现”。

先执行 CPU 结构检查：

```bash
python tests/check_project_layout.py
```

在已分配的空闲 GPU 上重跑最终诊断与正式对照：

```bash
python tools/reproduce.py graph --gpu 2
```

将 `2` 替换为实际分配的 GPU 编号。其他研究入口和逐阶段说明见下文“三层实验复现”。

## 已记录的结果

| 最终组合相对基线 | 变化 |
|---|---:|
| 混合负载输出吞吐 | +2.32% |
| TPOT p95 | −11.23% |
| 请求延迟 p95 | −9.38% |

主吞吐 +3% 门槛未通过，候选默认关闭。质量评估尚未证明严格全任务无损。以上结果适用于已记录的平台和工作负载，各层收益需要通过组合实验评估。

实验方法、结果和限制见各实验 README 及 runs/ 中的分析说明。[PDF 报告](report/vLLM分层性能优化研究报告.pdf)作为可选附件保存在 report/，不参与实验复现。

## 目录与开发

```text
common/               公共执行器、压测、资源检查、遥测与来源记录
application/          应用层代码、计划和实验数据
system_software/      系统软件代码、计划和实验数据
microarchitecture/    GPU 分析、微基准与 kernel 筛选
tools/                研究流程入口与结构检查
report/               可选的 PDF 研究报告
data/                 跨层共享语料、冻结请求与算法表
```

具体实验 README 解释模块分工、输入输出和验证方式。模型、依赖包、原始下载语料和编译缓存使用本地存储；版本控制保留代码、实验配置、冻结输入、实验原始记录（包括 trace）和分析数据；report/ 仅提交根目录的 PDF。

## 三层实验复现

所有命令在项目根目录、激活项目环境后执行。已测版本为 vLLM 0.10.1、PyTorch 2.7.1+cu128、RTX 4090；详细依赖见[环境记录](environment/README.md)。全新环境安装尚未验证。

模型放在 `.cache/models/Qwen2.5-7B-Instruct/`；服务入口支持 `VLLM_MODEL_PATH`，直接读取权重的矩阵微基准仍使用默认位置。将 ShareGPT 原始语料放到 `data/raw/`；GSM8K test 的 1319 题已随项目提供，文件名和来源见[数据说明](data/README.md)。需要重建基础请求子集时执行 `python data/prepare_sharegpt.py`。重测使用已有冻结请求、算法表和路由；重新筛选会改变实验条件。

| 层次及流程 | 完整入口 | 执行内容 |
|---|---|---|
| 应用层调度与页表 | `python tools/run_runtime_study.py --gpu 2` | 构建、局部验证、静态/动态预算、页表、NUMA 与精度对照 |
| 矩阵库算法 | `python tools/run_bf16_matrix_study.py --gpu 2 --reuse-tuning` | 使用冻结算法表，构建、数值检查、服务和受控诊断 |
| 融合与动态编译 | `python tools/run_bf16_fusion_study.py --gpu 2` | 融合验证、服务测量、相同 dot 消融、动态激活修正 |
| 微体系结构覆盖与 pairdot | `python tools/run_matrix_coverage_study.py --gpu 2` | 真实形状诊断、配置筛选、独立数值、服务消融及独立请求验证 |
| 系统软件图模式与组合 | `python tools/run_graph_runtime_study.py --gpu 2` | 四条件诊断、缓存候选、完整/分段图服务及质量评估 |

GPU 编号需替换为已分配且空闲的设备；同一设备串行执行。上述流程需要本地模型、完整输入、可用端口及足够的编译缓存和 trace 空间。开发流程会更新配置，应先完成开发和冻结，再执行最终组合测量。自动化范围、参数和分步执行见 [tools/README.md](tools/README.md)；三层实验关系分别见 [应用层](application/README.md)、[系统软件层](system_software/README.md)、[微体系结构层](microarchitecture/README.md)。

只执行单个实验时，按该目录 README 完成 prepare/build/validate 等前置步骤，再运行本地 run.py 或 run.sh，最后执行本地 analyze/summarize。跨实验来源由研究入口写入；手动执行必须提供明确的前置运行，不能仅启动最后一个服务就认为整个研究已复现。

一次运行的数据位于所属实验 `runs/<时间点>/raw/`，分析输出位于同次 `analysis/`，各自 README 说明文件内容。失败运行只覆盖已完成记录；完整服务运行应有 raw/status.json 的 completed 状态并通过对应审计。发现同卡外部进程时停止自身任务，资源可用后重新执行。

实验执行不依赖外部 AI API 或形式化求解器。形式化规格和条件化论证不等同机器检查证明；若以后增加求解器，应随实验提供版本、依赖、输入及执行命令。

已有结果的 CPU 检查：

```bash
python tests/check_project_layout.py
python -m unittest discover -s tests
```

## 全部优化点的复现索引

环境、模型和输入准备完成后，使用同一个入口执行完整研究或单点复现。以下示例的 GPU 2 必须替换为已分配的空闲设备。

```bash
# 查看执行顺序，不启动 GPU、不修改实验配置
python tools/reproduce.py all --dry-run
# 检查依赖、模型分片、输入、端口与 GPU 是否可用
python tools/reproduce.py all --gpu 2 --check
# 一条命令串行执行全部流程
python tools/reproduce.py all --gpu 2
# 单独复现某个优化方向，自动带上其前置流程
python tools/reproduce.py sampler --gpu 2
python tools/reproduce.py graph --gpu 2
# 也可用已有实验目录标识选择对应流程
python tools/reproduce.py application/source_sampler --gpu 2
```

“全部”包含下表 15 条测量与分析流程，覆盖三层 33 个实验/实现目录。它重跑已实现的实验范围：元数据仍为 CPU 局部验证；机制组件随所属流程构建和使用；PMU 权限不足只记录采集不可用。不会把这些记录当成新增的 GPU 集成或机器证明。

### 流程、步骤与依赖

单点指完整的优化研究流程，包含必要的构建、数值验证、前后基线和分析；相关消融、服务对照可能同时测量多个条件。前置流程自动串行执行一次，不从历史 runs 中挑选结果冒充本次前置测量。

| 流程 ID | 优化点及复现范围 | 自动前置流程 |
|---|---|---|
| `baseline` | 基础基线 | 无 |
| `load-sweep` | 到达率与排队拐点 | 无 |
| `kv-capacity` | KV 容量与抢占因果对照 | 无 |
| `batch-budget` | 固定调度预算 | 无 |
| `sampler` | greedy 采样快路径 | 无 |
| `decode-metadata` | 单 token 元数据 CPU 差分与计时 | 无 |
| `call-stacks` | 自身进程 Python 调用栈 | 无 |
| `decode-profile` | 受控 decode、混合负载、GPU 校准及精度微基准 | 无 |
| `linear-precision` | BF16、FP8 W8A8、Marlin W8A16 服务与质量 | 无 |
| `matrix-characterization` | 真实权重矩阵布局、精度与库调用筛选 | 无 |
| `runtime` | 两版动态调度、页表、NUMA 与逐通道 FP8 | 无 |
| `bf16-matrix` | cuBLASLt 筛选、冻结、数值与服务对照 | `matrix-characterization` |
| `fusion` | 初版融合、编译语义、动态激活修正 | `bf16-matrix` |
| `pairdot` | 形状覆盖、CPU/GPU 关联、pairdot 消融与独立请求验证 | `bf16-matrix`、`fusion` |
| `graph` | 图运行时诊断、缓存原型、完整图及组合质量 | `pairdot` |

每一行的启动命令都是 `python tools/reproduce.py <流程ID> --gpu 2`。其中 `bf16-matrix` 默认重新筛选算法，`pairdot` 默认重新筛选路由；它们会更新开发配置，因此总流程将其安排在最终组合之前。相同机器上的重测也可能未通过原性能门槛，届时停止并保留失败证据。

### 三层全部目录对应关系

下表既包含优化点，也包含基线、诊断及为优化提供实现的组件。选择任一目录标识会调用表中的完整流程；共享依赖不会重复执行。

| 层/实验标识 | 实验说明与本地源码 | 自动流程 |
|---|---|---|
| `application/adaptive_scheduler` | [两版动态预算调度](application/experiments/adaptive_scheduler/README.md) | `runtime` |
| `application/baseline` | [基础基准](application/experiments/baseline/README.md) | `baseline` |
| `application/batch_scheduler` | [固定调度预算对照](application/experiments/batch_scheduler/README.md) | `batch-budget` |
| `application/bf16_fusion` | [两版融合的性能与质量](application/experiments/bf16_fusion/README.md) | `fusion` |
| `application/bf16_fusion_dynamic` | [第二版融合对照](application/experiments/bf16_fusion_dynamic/README.md) | `fusion` |
| `application/bf16_matrix` | [BF16库算法专项](application/experiments/bf16_matrix/README.md) | `bf16-matrix` |
| `application/graph_modes` | [分段/完整图正式对照](application/experiments/graph_modes/README.md) | `graph` |
| `application/kv_capacity` | [KV容量因果对照](application/experiments/kv_capacity/README.md) | `kv-capacity` |
| `application/load_sweep` | [负载扫描](application/experiments/load_sweep/README.md) | `load-sweep` |
| `application/matrix_census` | [真实M/CPU/GPU标记与overlay](application/experiments/matrix_census/README.md) | `pairdot` |
| `application/pairdot` | [四方案消融与质量](application/experiments/pairdot/README.md) | `pairdot` |
| `application/pairdot_holdout` | [独立请求验证](application/experiments/pairdot_holdout/README.md) | `pairdot` |
| `application/runtime_policies` | [静态/动态预算及页表服务对照](application/experiments/runtime_policies/README.md) | `runtime` |
| `application/source_bf16_fusion` | [旧融合与动态激活](application/experiments/source_bf16_fusion/README.md) | `fusion` |
| `application/source_bf16_fusion_dynamic` | [动态激活修正](application/experiments/source_bf16_fusion_dynamic/README.md) | `fusion` |
| `application/source_bf16_gemm` | [cuBLASLt接入与旧融合kernel](application/experiments/source_bf16_gemm/README.md) | `bf16-matrix` |
| `application/source_bf16_pairdot` | [成对单dot源码与路由](application/experiments/source_bf16_pairdot/README.md) | `pairdot` |
| `application/source_block_table` | [脏行同步源码](application/experiments/source_block_table/README.md) | `runtime` |
| `application/source_decode_metadata` | [decode元数据源码](application/experiments/source_decode_metadata/README.md) | `decode-metadata` |
| `application/source_sampler` | [greedy采样源码](application/experiments/source_sampler/README.md) | `sampler` |
| `system_software/bf16_cublaslt` | [原生库绑定与算法路由](system_software/experiments/bf16_cublaslt/README.md) | `bf16-matrix` |
| `system_software/bf16_fusion` | [实际编译激活语义](system_software/experiments/bf16_fusion/README.md) | `fusion` |
| `system_software/call_stacks` | [自身进程调用栈](system_software/experiments/call_stacks/README.md) | `call-stacks` |
| `system_software/graph_runtime` | [图粒度/分配/提交诊断](system_software/experiments/graph_runtime/README.md) | `graph` |
| `system_software/linear_precision` | [BF16/FP8/Marlin与质量](system_software/experiments/linear_precision/README.md) | `linear-precision` |
| `system_software/matrix_runtime` | [CPU运行时分析入口](system_software/experiments/matrix_runtime/README.md) | `pairdot` |
| `system_software/numa_transfer` | [进程NUMA传输校准](system_software/experiments/numa_transfer/README.md) | `runtime` |
| `system_software/numa_vllm` | [完整服务CPU亲和性](system_software/experiments/numa_vllm/README.md) | `runtime` |
| `system_software/source_channel_fp8` | [FP8逐通道源码](system_software/experiments/source_channel_fp8/README.md) | `runtime` |
| `microarchitecture/bf16_gemm` | [真实权重BF16算法/融合筛选](microarchitecture/experiments/bf16_gemm/README.md) | `bf16-matrix` |
| `microarchitecture/block_table_transfer` | [同步次数/数据量消融](microarchitecture/experiments/block_table_transfer/README.md) | `runtime` |
| `microarchitecture/decode_profile` | [GPU时间线/带宽/GEMM校准](microarchitecture/experiments/decode_profile/README.md) | `decode-profile` |
| `microarchitecture/matrix_coverage` | [真实形状时间覆盖与pairdot筛选](microarchitecture/experiments/matrix_coverage/README.md) | `pairdot` |

### 开始前需要准备

- 按 [environment/README.md](environment/README.md) 和 [版本清单](environment/requirements-measured.txt)准备已测环境。完整流程还需 `nvcc`、C++ 编译器及 `py-spy`（`python -m pip install -e '.[profiling]'`）。驱动、CUDA 与库算法依赖匹配的 GPU 环境。
- 完整模型放在 `.cache/models/Qwen2.5-7B-Instruct/`，包含 tokenizer、配置、索引与全部 safetensors 分片。总入口固定使用该位置，因为部分真实权重微基准读取默认目录。
- 保留仓库中的冻结请求和输入；`data/raw/gsm8k_test.jsonl` 已提供。独立请求选择需要自行取得 `data/raw/ShareGPT_V3_unfiltered_cleaned_split.json`，核对 `data/prepared/sharegpt/manifest.json` 的原始语料 hash。按 [数据说明](data/README.md)准备完整输入。
- 使用独占的已分配 GPU，预留端口 18880–18894、编译缓存、trace 空间及连续运行时间。调用栈采集还需要系统允许跟踪自身子进程；脚本不会修改全局权限。无外部 AI API 或形式化求解器依赖。

`--check` 能检查文件、版本与资源的基本条件；不能代替驱动、编译器和 profiler 在目标机器上的实际运行验证。全新机器的全部 GPU 流程尚未验证。

### 运行记录、失败与恢复

启动时打印 `.cache/reproduction/<时间点>/state.json`；同目录保留每步日志，状态记录命令、完成流程、新运行路径及失败位置。具体实验的原始数据仍在所属实验的 `runs/<时间点>/raw/`，分析结果在同次 `analysis/`，自动补充数据 README。report/ 不参与执行。

遇到命令失败、实验失败状态、门槛拒绝或新运行路径不唯一时立即停止。排查打印的日志后，可恢复：

```bash
python tools/reproduce.py all --gpu 2 --resume .cache/reproduction/<时间点>/state.json
```

恢复要求目标、GPU 与流程定义相同；跳过完整成功的流程，从中断流程开头重跑，创建新的测量记录。部分失败结果保留，不拼接为完整结果。修改了流程定义则应开启新会话。入口使用项目锁防止同一 checkout 的两个总流程同时改写配置；其他程序占用 GPU 时仍由实验采集器检查。

精确的脚本参数与逐步操作见 [tools/README.md](tools/README.md) 和上表的实验说明。`tools/experiments.py --step` 保留为高级分步入口，不会自动执行依赖；完整复现使用 `tools/reproduce.py`。
