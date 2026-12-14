# pairdot 源码与独立验证

通过成对列映射合并 gate/up 的 dot，扩大可用形状覆盖并保持 BF16 投影舍入。

## 负载与实验步骤

读取本层共享 pairdot 路由表、未参与筛选的真实权重层，以及不同 M 和输入尺度的随机张量。

build.py 生成 qwen2 overlay；kernel.py 执行矩阵融合，runtime.py 进行形状路由、预热和回退。validate.py 输出 162 组数值和 18 组性能检查及编译/图捕获结果。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [routing.json](../data/pairdot/routing.json)

| 文件 | 在实验中的作用 |
|---|---|
| [build.py](build.py) | 读取固定版本安装源码，生成本地覆盖、补丁和源码 hash。 |
| [kernel.py](kernel.py) | pairdot 的 Triton 矩阵计算实现。 |
| [runtime.py](runtime.py) | 候选运行时、启用条件、预热、分派与回退。 |
| [validate.py](validate.py) | 读取独立层权重，检查数值/尺度、形状路由、回退、CUDA Graph、Torch 编译与局部性能。 |
| [overlay/](overlay) | build.py 生成的原版/候选源码及进程局部加载入口。 |
| [source-manifest.json](source-manifest.json) 与本目录 patch | 构建时记录安装源码版本、hash 和修改差分。 |

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/source_bf16_pairdot --gpu 2
```

对应完整流程为 `pairdot`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
python application/experiments/source_bf16_pairdot/build.py
GPU_INDEX=2 python application/experiments/source_bf16_pairdot/validate.py
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [build.py](build.py) | 实现准备：基于指定版本源码生成本地覆盖和源码来源清单；不采集服务性能。 |
| [validate.py](validate.py) | 局部验证采集：执行数值、形状、回退或性能检查，保存逐用例结果。 |

实现与采集辅助文件：

| 文件 | 职责 |
|---|---|
| [runtime.py](runtime.py) | 该优化的运行时接入与条件分派；由本目录 build.py 生成的覆盖代码调用。 |
| [kernel.py](kernel.py) | pairdot 单 dot 成对列映射 kernel，保持投影舍入边界；按冻结 routing 配置调用。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

