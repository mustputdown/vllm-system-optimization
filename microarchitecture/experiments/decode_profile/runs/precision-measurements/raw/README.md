# Decode 时间线与设备校准 · precision-measurements · 原始运行记录

实验步骤与源码入口见 [实验说明](../../../README.md)。

这里保存本次运行产生的测量记录，以及解释这些记录所需的配置、输入、环境和日志。运行器当场写入的单轮指标、误差与计时随测量记录保留。

## 文件含义

| 文件或文件族 | 内容 | 示例 |
|---|---|---|
| `bf16_fp8.json` | JSON 记录，顶层字段为 `gpu_index`、`gpu`、`torch`、`seed`、`note`、`rows`。 | [bf16_fp8.json](bf16_fp8.json) |
| `bf16_fp8_rotating.json` | JSON 记录，顶层字段为 `gpu_index`、`gpu`、`torch`、`seed`、`note`、`rows`。 | [bf16_fp8_rotating.json](bf16_fp8_rotating.json) |
| `bf16_marlin_rotating.json` | JSON 记录，顶层字段为 `gpu_index`、`gpu`、`rows`、`note`。 | [bf16_marlin_rotating.json](bf16_marlin_rotating.json) |
| `bf16_marlin_prefill_rotating.json` | JSON 记录，顶层字段为 `gpu_index`、`gpu`、`rows`、`note`。 | [bf16_marlin_prefill_rotating.json](bf16_marlin_prefill_rotating.json) |
