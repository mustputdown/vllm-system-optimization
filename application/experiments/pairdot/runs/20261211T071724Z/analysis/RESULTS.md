# 库算法与 pairdot 四方案消融

分别测量库算法、pairdot、组合与原版；完整质量和独立验证由 summarize/finalize 处理。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。

|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|baseline_before|sharegpt512|2|2938.9|228.5|58.68|20122|0.0|
|baseline_before|decode1|2|61.6|38.6|16.17|6230|0.0|
|baseline_before|decode32|2|1492.1|769.4|20.80|8230|0.0|
|baseline_before|decode64|2|2543.7|1547.0|24.25|9642|0.0|
|lt_only|sharegpt512|2|2925.6|429.5|58.78|20144|0.0|
|lt_only|decode1|2|61.4|38.0|16.23|6252|0.0|
|lt_only|decode32|2|1471.2|779.0|21.00|8341|0.0|
|lt_only|decode64|2|2556.1|1544.1|24.06|9605|0.0|
|pairdot_only|sharegpt512|2|2986.9|208.5|51.81|18220|0.0|
|pairdot_only|decode1|2|61.6|37.1|16.17|6229|0.0|
|pairdot_only|decode32|2|1545.8|734.4|20.01|7944|0.0|
|pairdot_only|decode64|2|2663.9|1467.9|23.09|9217|0.0|
|combined|sharegpt512|3|2992.1|205.6|51.37|18102|0.0|
|combined|decode1|3|61.9|38.9|16.08|6198|0.0|
|combined|decode32|3|1543.7|733.6|20.08|7954|0.0|
|combined|decode64|3|2662.9|1473.1|23.05|9219|0.0|
|baseline_after|sharegpt512|2|2950.2|222.8|56.75|19724|0.0|
|baseline_after|decode1|2|61.7|38.1|16.15|6224|0.0|
|baseline_after|decode32|2|1499.8|762.9|20.70|8189|0.0|
|baseline_after|decode64|2|2561.5|1535.2|24.02|9585|0.0|
