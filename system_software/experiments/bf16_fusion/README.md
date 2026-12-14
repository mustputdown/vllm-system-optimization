# 融合激活的编译语义证据

确定服务实际执行的激活与舍入边界，为初版融合及动态修正提供数值参考。

## 负载与实验步骤

输入为已采集的 Inductor/Triton 激活源码片段、原文件位置和 hash，保存于 runs/diagnostics/activation-provenance.json。

读取 activation-provenance.json 核对服务中的真实激活。候选构建和数值验证分别由应用层 source_bf16_fusion 和 source_bf16_fusion_dynamic 执行。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [workloads.json](../../../data/workloads/bf16_service/workloads.json)
- [workload-manifest.json](../../../data/workloads/bf16_service/workload-manifest.json)

[analyze.py](analyze.py) 分析某次融合服务日志中指定的编译缓存，关联正式窗口时间，生成 compiler-variants.json 与代表 TTIR。输入服务运行及输出 analysis/ 归所属应用实验；本目录的 diagnostics/raw/ 则保存编译语义的局部原始证据。源码修改入口位于 [build.py](../../../application/experiments/source_bf16_fusion/build.py)。

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py system_software/bf16_fusion --gpu 2
```

对应完整流程为 `fusion`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python tools/run_bf16_fusion_study.py --gpu 2
```

本目录不提供独立服务启动器；服务采集分别由应用层两个融合实验负责。包含前置步骤的研究入口为 [run_bf16_fusion_study.py](../../../tools/run_bf16_fusion_study.py)。输入重新生成会改变实验条件，已有结果重测使用所链接的冻结输入。

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [analyze.py](analyze.py) | 读取指定融合服务运行的 server.log、性能窗口和服务自己的编译缓存，生成同次 analysis/compiler-variants.json 与代表 TTIR。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。


```bash
python system_software/experiments/bf16_fusion/analyze.py "$FUSION_RUN"
```

缓存必须仍属于该服务且可读取；已有 compiler-variants.json 可直接用于重算服务统计，不把当前缓存当作旧运行的新证据。
