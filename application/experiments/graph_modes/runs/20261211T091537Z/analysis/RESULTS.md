# 原版与应用优化下的分段/完整图对照

区分完整图独立收益、应用优化上的增量与最终组合收益。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。

|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|baseline_before|sharegpt512|2|2926.2|234.1|60.46|20450|0.0|
|baseline_before|decode1|2|61.4|38.9|16.23|6253|0.0|
|baseline_before|decode32|2|1492.7|776.9|20.84|8227|0.0|
|baseline_before|decode64|2|2547.3|1558.8|24.12|9625|0.0|
|original_full|sharegpt512|2|2952.2|231.8|59.05|20059|0.0|
|original_full|decode1|2|62.9|38.6|15.85|6109|0.0|
|original_full|decode32|2|1526.8|774.6|20.24|8043|0.0|
|original_full|decode64|2|2594.6|1561.1|23.69|9462|0.0|
|optimized_piece|sharegpt512|2|2970.1|212.7|54.51|18943|0.0|
|optimized_piece|decode1|2|61.6|37.7|16.17|6231|0.0|
|optimized_piece|decode32|2|1540.6|741.1|20.14|7971|0.0|
|optimized_piece|decode64|2|2646.9|1492.4|23.17|9275|0.0|
|optimized_full|sharegpt512|3|2994.0|212.5|53.27|18494|0.0|
|optimized_full|decode1|3|62.8|37.2|15.85|6109|0.0|
|optimized_full|decode32|3|1574.1|744.7|19.63|7800|0.0|
|optimized_full|decode64|3|2693.2|1485.7|22.80|9113|0.0|
|baseline_after|sharegpt512|2|2926.4|231.9|59.54|20367|0.0|
|baseline_after|decode1|2|61.6|37.9|16.16|6229|0.0|
|baseline_after|decode32|2|1488.7|775.4|20.77|8248|0.0|
|baseline_after|decode64|2|2550.4|1552.1|24.09|9626|0.0|
