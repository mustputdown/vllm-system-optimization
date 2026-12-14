# 初始服务基线

建立固定请求集下不同到达率的服务吞吐、TTFT、TPOT 和请求延迟基线。

## 负载与实验步骤

共享 ShareGPT 子集含 512 条，vLLM 按 seed 20261209 打乱后每轮取 100 条；到达率 1、2、4 req/s，各重复三轮。输入 32–1024 token、参考输出 16–512 token。

run.sh 启动 BF16 服务，显存预算 0.8、最大上下文 4096、关闭前缀缓存。先单独预热 20 条，再完成九个测量窗口，检查实际工作量并调用汇总。

## 输入与源码入口

本实验读取以下输入。共享范围由目录位置体现，专用输入放在本目录 data/。

- [sharegpt_baseline.json](../../../data/prepared/sharegpt/sharegpt_baseline.json)
- [lengths.json](../../../data/prepared/sharegpt/lengths.json)

| 文件 | 在实验中的作用 |
|---|---|
| [run.sh](run.sh) | 基线启动入口，执行预热、九个测量窗口、工作量检查和汇总。 |
| [validate.py](validate.py) | 读取指定运行目录，核对每轮 100 条请求、输入/输出 token 工作量及错误情况。 |
| [summarize.py](summarize.py) | 逐轮提取压测指标，再按到达率计算重复轮次均值与样本标准差，生成统计表和曲线。 |

预期每轮累计 18263 个输入 token、21689 个输出 token，请求清单来自共享输入中的 measured-requests.json。

## 自动复现

在项目根目录准备好环境、默认路径模型和输入后执行：

```bash
python tools/reproduce.py application/baseline --gpu 2
```

对应完整流程为 `baseline`，自动执行必要的前置流程和相关对照。用 `--dry-run` 查看范围与顺序；GPU 编号须替换为已分配的空闲设备。环境、失败恢复及全部优化点见[根目录复现索引](../../../README.md#全部优化点的复现索引)。

## 如何执行

以下命令在项目根目录、已激活的项目环境中执行。GPU 示例编号应替换为已分配的空闲 GPU。

```bash
GPU_INDEX=2 bash application/experiments/baseline/run.sh
```

## 输出与读取

本实验的测量、局部验证或诊断产物统一位于 [runs/](runs/README.md)。索引按运行时间列出原始记录与分析结果，各目录的 README 解释实际文件。

完整结果及限制见 研究报告（可选附加报告）；环境与运行准备见 [复现说明](../../../README.md)。

## 采集、分析与报告的边界

| 脚本入口 | 职责与输出 |
|---|---|
| [run.sh](run.sh) | 采集入口：启动基线服务、预热和固定工作量测量。 |
| [summarize.py](summarize.py) | 实验汇总：组织本实验统计、机制与质量证据，生成 analysis/ 中的机器汇总和文字结论。 |
| [validate.py](validate.py) | 局部验证采集：执行数值、形状、回退或性能检查，保存逐用例结果。 |

执行顺序为：准备输入/实现 → 采集 → 分析 → 必要的跨运行汇总。构建和采集可能需要 GPU；处理已有记录使用运行目录作为参数，不重新测量。分析产物只覆盖实际完成的记录。

本次文件含义见 [运行索引](runs/README.md) 中各时间点的 raw/README.md 与 analysis/README.md。

