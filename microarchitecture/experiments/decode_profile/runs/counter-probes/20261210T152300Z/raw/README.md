# Decode 时间线与设备校准 · 20261210T152300Z · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

本次状态记录为 `见 status.json`。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `output.log` | 计数器工具输出，包括权限、注入失败或采集结果。 | [output.log](output.log) |
| `status.json` | 本次脚本写出的状态与完成计数。 | [status.json](status.json) |
| `command.json` | 实际启动该探测或验证的命令。 | [command.json](command.json) |
