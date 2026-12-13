# 20261211T065939Z · analysis

从本次测量记录计算的检查、统计、图表及总结。

执行与处理脚本见对应实验的 README。

| 文件或目录 | 类型 |
|---|---|
| [validation-summary.json](validation-summary.json) | 本次 analysis 记录 |


处理入口为 [prepare_analysis.py](../../../../prepare_analysis.py)；传入本次运行目录，读取 raw/，不会启动模型服务。

| 文件 | 内容 |
|---|---|
| [validation-summary.json](validation-summary.json) | pairdot 独立形状验证的 NRMSE、局部加速比及极值，不包含开发筛选记录。 |
| [input-sources.json](input-sources.json) | 逐个分析产物所读取的 raw 相对路径与 SHA256，用于追溯本次处理的真实输入。 |

```bash
python application/experiments/source_bf16_pairdot/prepare_analysis.py application/experiments/source_bf16_pairdot/runs/validation/20261211T065939Z
```
