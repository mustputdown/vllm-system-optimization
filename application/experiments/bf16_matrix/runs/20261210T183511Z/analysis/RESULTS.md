# 冻结 cuBLASLt 算法服务对照

比较冻结 BF16 库算法与前后原版，受控并发诊断单独统计。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。

|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|baseline_before|sharegpt512|2|2943.0|228.1|57.92|19943|0.0|
|baseline_before|decode1|2|61.6|39.4|16.18|6237|0.0|
|baseline_before|decode64|2|2552.1|1552.7|24.09|9620|0.0|
|baseline_before|phase_shift96|2|2110.7|3714.7|70.58|12835|0.0|
|bf16_tuned|sharegpt512|3|2939.7|227.9|59.00|20131|0.0|
|bf16_tuned|decode1|3|61.7|36.8|16.14|6219|0.0|
|bf16_tuned|decode64|3|2578.2|1547.8|23.79|9522|0.0|
|bf16_tuned|phase_shift96|3|2118.4|3708.7|69.94|12780|0.0|
|baseline_after|sharegpt512|2|2931.7|231.2|59.23|20260|0.0|
|baseline_after|decode1|2|61.8|37.4|16.13|6214|0.0|
|baseline_after|decode64|2|2554.8|1550.5|24.07|9610|0.0|
|baseline_after|phase_shift96|2|2105.3|3739.2|70.90|12862|0.0|
