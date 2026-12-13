# BF16、FP8 与 Marlin 跨运行比较

由本实验 summarize_layers.py 读取 20261210T152134Z（W8A8）与 20261210T153850Z（W8A16）的记录构建；随 W8A8 运行保存，包含两个运行的对照，不代表额外测量。

| 文件 | 内容 |
|---|---|
| cross-layer.json | 三种精度路径的性能、质量、显存和 GPU kernel 分类比较 |
| own-process-metrics.csv | 自身进程的资源指标表 |
| cross-layer-tradeoffs.png | 性能与质量权衡图 |
| final-checks.json | 当时记录的安装源码与语法核验结论 |

复算：在项目根目录执行本实验 summarize_layers.py，依次传入 W8A8 运行目录、W8A16 运行目录、本目录路径。完整负载和前置条件见实验 README。
