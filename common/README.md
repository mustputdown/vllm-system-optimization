# 公共基础能力

这里只放多个实验使用、且不依赖具体优化名称或历史运行编号的代码。

| 模块 | 共享职责 |
|---|---|
| [runner.py](runner.py) | 按调用实验的计划执行服务生命周期、测量窗口、质量任务和本地分析入口 |
| [benchmark.py](benchmark.py) | 固定工作量流式请求、usage 与单窗口延迟/吞吐记录 |
| [quality.py](quality.py) | 多个实验共用的 GSM8K 请求、答案解析与逐题记录协议 |
| [analysis.py](analysis.py) | 重复轮次均值/标准差、表格输出、单次分析输入 hash 记录 |
| [service_analysis.py](service_analysis.py) | 同一服务记录格式的步骤对齐、固定工作量/环境审计、配对比较与质量区间 |
| [artifacts.py](artifacts.py) | 单次运行 raw/ 与 analysis/ 的读写定位 |
| [datasets.py](datasets.py) | 根据实验目录的 experiment.json 解析冻结输入位置 |
| [provenance.py](provenance.py) | 记录测量时源码 hash，读取明确标记来源的源码核验结果 |
| [resources.py](resources.py)、[proc.py](proc.py)、[monitor.py](monitor.py)、[process.py](process.py) | GPU 归属、指标、拓扑、遥测和自身进程清理 |

## 调用关系

实验的 run.py 调用公共执行器；本地 experiment.json 声明输入位置，本地计划声明各阶段的覆盖路径、环境、启动标记、冻结配置及质量协议。执行器调用同一实验的 analyze.py，不通过实验名称选择其他实验的入口。

实验的 analyze.py、summarize.py、prepare_analysis.py 组织各自的处理过程，可以复用公共统计函数。所有输出归属于本次 runs/<时间点>/raw/ 或 analysis/。没有分析产物时不创建空 analysis/。


源码 hash 用于说明测量依赖，不在数据目录复制历史源码树。已有 source-checks.json 的 origin 说明检查是否来自原运行，统计重算不会自动宣称重新完成源码验证。
