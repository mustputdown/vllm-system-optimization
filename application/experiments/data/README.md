# 应用层实验共享输入

| 目录 | 使用者与内容 |
|---|---|
| [pairdot/](pairdot) | source_bf16_pairdot 运行时与构建、验证、独立请求选择共同使用的冻结 routing.json |

仅 bf16_matrix 和 pairdot_holdout 使用的负载分别位于它们自己的 data/。跨层共同读取的 ShareGPT、调度三组输入与四组 BF16 服务输入位于项目根 data/。
