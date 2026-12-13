# 冻结路由后的独立请求验证

只使用冻结路由后的独立请求，分别解释常规到达和 burst；不重新选择配置。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。

|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|baseline_before|sharegpt_holdout128|2|1550.6|125.7|26.57|10023|0.0|
|baseline_before|burst_holdout96|2|3158.5|1807.7|28.59|7744|0.0|
|combined|sharegpt_holdout128|3|1567.0|120.9|25.43|9754|0.0|
|combined|burst_holdout96|3|3299.9|1719.2|27.45|7418|0.0|
|baseline_after|sharegpt_holdout128|2|1552.8|132.9|26.57|10004|0.0|
|baseline_after|burst_holdout96|2|3166.9|1787.3|28.67|7731|0.0|
