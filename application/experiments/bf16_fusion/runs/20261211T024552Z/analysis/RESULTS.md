# BF16 矩阵与 SwiGLU 初版融合

原版前后对照融合候选；重点检查局部覆盖与正式窗口新增编译变体。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。

|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|baseline_before|sharegpt512|2|2954.6|221.6|55.57|19331|0.0|
|baseline_before|decode1|2|61.6|38.2|16.17|6230|0.0|
|baseline_before|decode32|2|1497.2|759.3|20.67|8202|0.0|
|baseline_before|decode64|2|2558.0|1526.9|24.03|9589|0.0|
|bf16_fusion|sharegpt512|3|2565.9|4459.9|100.39|30044|0.0|
|bf16_fusion|decode1|3|61.8|37.1|16.13|6215|0.0|
|bf16_fusion|decode32|3|1521.4|830.9|20.41|8071|0.0|
|bf16_fusion|decode64|3|2624.0|1567.9|23.43|9356|0.0|
|baseline_after|sharegpt512|2|2952.1|219.9|56.53|19592|0.0|
|baseline_after|decode1|2|61.8|38.8|16.12|6213|0.0|
|baseline_after|decode32|2|1498.2|765.7|20.65|8196|0.0|
|baseline_after|decode64|2|2563.2|1532.7|24.01|9578|0.0|
