# 实验自动化复现

本目录串联多个实验的采集和验证步骤。单个实验的源码、输入和结果仍位于所属实验目录。

## 前置条件

在项目根目录执行，先按[项目说明](../README.md)安装环境、准备模型、ShareGPT 和完整 GSM8K test 输入。使用已分配的空闲 GPU，检查端口可用；同一卡上串行运行。源码覆盖依赖 vLLM 0.10.1，局部 kernel 和库算法依赖记录中的 PyTorch/CUDA/硬件版本。

实验不调用外部 AI API 或形式化求解器，不需要对应服务账号或求解器环境。形式化论证的范围见报告附录。

## 完整流程入口

| 命令 | 执行顺序和前置关系 |
|---|---|
| `python tools/run_runtime_study.py --gpu 2` | 构建调度/页表/FP8实现 → 局部验证 → NUMA传输校准 → 调度服务对照 → 第二版策略、页表微基准、NUMA服务及质量验证 |
| `python tools/run_bf16_matrix_study.py --gpu 2 --reuse-tuning` | 准备请求 → 使用冻结算法表 → 构建和数值验证 → 服务对照 → 独立受控诊断 → 分析；去掉 reuse-tuning 会重新校准算法 |
| `python tools/run_bf16_fusion_study.py --gpu 2` | 构建及筛选融合 → 数值验证 → 初版服务 → 同dot融合消融 → 动态激活修正 → 两版结果核验 |
| `python tools/run_matrix_coverage_study.py --gpu 2` | 构建形状标记 → CUDA/CPU诊断 → 覆盖分析 → pairdot配置筛选 → 独立数值验证 → 四方案服务消融 → 独立请求验证 |
| `python tools/run_graph_runtime_study.py --gpu 2` | 构建冻结候选及标记 → 四条件运行时诊断 → 缓存源码候选检查 → 五阶段服务与质量验证 → 组合分析 |

`run_matrix_coverage_study.py` 和 `run_graph_runtime_study.py` 的 `--diagnostics-only` 只执行各自诊断部分。所有入口的完整参数可用 `--help` 查看。融合流程默认使用新的编译缓存命名空间；`--reuse-compiler-cache` 用于热缓存实验，不能直接替代首次编译条件。

`run_runtime_followups.py <REFERENCE_RUN>` 是 runtime 研究调用的后续串行入口：等待已完成前置运行，再安排第二版策略、页表、NUMA 与质量测量。它需要前置运行的状态、环境及来源记录，不是独立研究起点。

## 分步执行

1. 选定研究入口，在对应层 README 查看实验递进关系和负载。
2. 按具体实验 README 准备冻结输入、构建覆盖、执行局部数值验证。
3. 启动该实验本地 run.py/run.sh，保存打印的运行路径。服务可用 GPU_INDEX、PORT 指定设备和端口。
4. 对该路径执行本地 analyze.py，随后按实验要求执行 summarize.py、finalize.py 或专项诊断。部分实验没有这些步骤，以实际 README 为准。
5. 跨运行比较必须提供当前运行的 reference、diagnosis、holdout 或 study-context；完整入口会自动记录这些关联。手动执行时参照该入口中的调用顺序与参数。

配置筛选会更新 tuning/routing。先完成开发与冻结，再执行最终组合复测；不要并发启动会改写同一配置的流程。

## 输出与失败处理

原始测量写入各实验 runs/<时间点>/raw/，分析写入同次 analysis/。目录内 README 解释实际文件。正式性能与 profiler 诊断分别计量。状态 completed 和对应审计通过才表示该次流程完成；failure.json、服务日志和部分 progress.json 用于定位失败，不能算作完整结果。

脚本会检查 GPU 归属并清理自身进程。完整服务测量及编译可能持续较长时间，需预留连续设备时段；重新启动会创建新运行，不自动把失败窗口拼成成功实验。

## 全部实验的统一分步入口

`experiments.json` 覆盖三层全部 33 个目录，列出每个实验可执行的本地步骤。无独立执行步骤的实现或机制目录明确标记，不创建虚假测量。完整研究使用上表串行入口；单点复现和离线分析统一使用下列编排入口：

```bash
python tools/experiments.py
python tools/experiments.py application/baseline
python tools/experiments.py application/baseline --step run.sh --gpu 2
python tools/experiments.py application/baseline --step summarize.py -- application/experiments/baseline/runs/20261209T151033Z
python tools/experiments.py application/graph_modes --step run.py --gpu 2 --dry-run
```

先查看对应实验 README 完成输入、构建和局部验证，再按顺序执行列出的步骤。`--` 后的参数原样传给本地脚本；`--dry-run` 显示命令而不执行。分步模式不会替用户猜测前置运行，也不会把分析目录中缺失的结果当作成功。

后续编排均位于本目录：`run_bf16_matrix_followup.py` 接受正式运行，启动受控诊断；`run_dynamic_fusion.py` 接受 --reference-run 和 --gpu；`run_pairdot_holdout.py` 接受开发运行；`run_channel_fp8.py` 接受 runtime 前置运行。它们由完整研究入口调用，也可在前置条件完成后单独执行。输入构造、配置准备及具体测量仍由实验源码实现。
