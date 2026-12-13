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
python tools/run_graph_runtime_study.py --gpu 2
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

## 全部实验的编排入口

`python tools/experiments.py` 列出全部 33 个目录；指定 `层/实验名` 查看可执行步骤，再用 `--step` 调用本地采集或分析。完整流程和分步前置条件见 [tools/README.md](tools/README.md)。具体算法、采集和分析实现仍在实验目录。

精确环境记录见 [environment/](environment/README.md)。核心项目不依赖 report/；删除或不下载报告目录仍可准备环境、执行实验和运行测试。已有测量的独立数值检查使用 `python tests/validate_results.py`，结果默认写入被忽略的 .cache/checks/results/；使用方式见 [tests/README.md](tests/README.md)。
