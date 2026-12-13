# 自身服务调用栈诊断 · 20261210T163202Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

对应的离线处理结果见 [analysis 数据说明](../analysis/README.md)。

本次状态记录为 `见 status.json`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `server.pid` | 采集时服务进程的 PID 记录。 | [server.pid](server.pid) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `capture.gate` | 协调 tracer 开始采样的控制文件。 | [capture.gate](capture.gate) |
| `stacks.folded` | py-spy 原始折叠栈，每行是调用链及观测次数。 | [stacks.folded](stacks.folded) |
| `diagnostic.json` | 调用栈采样对应的诊断请求及执行结果。 | [diagnostic.json](diagnostic.json) |
| `server-command.json` | 本阶段实际服务启动命令。 | [server-command.json](server-command.json) |
| `tracer-command.json` | py-spy 的采集参数与目标进程。 | [tracer-command.json](tracer-command.json) |
| `warmup-command.json` | 本次运行附带的配置、来源或工具记录。 | [warmup-command.json](warmup-command.json) |
| `service-metrics.json` | 采集窗口内服务指标及工作量记录。 | [service-metrics.json](service-metrics.json) |
| `diagnostic-command.json` | 本次运行附带的配置、来源或工具记录。 | [diagnostic-command.json](diagnostic-command.json) |
| `*.log` | 服务、预热、压测或质量任务的过程日志，失败时先检查对应日志。 | [diagnostic.log](diagnostic.log) |
