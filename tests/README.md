# 项目检查与已有结果核验

这些检查保护统计逻辑、实验输入、数据位置和失败清理行为。它们在 CPU 上执行，不启动模型服务或 GPU 测量，也不依赖 report/。

## 文件职责

| 文件 | 检查内容 | 所需数据 |
|---|---|---|
| [test_artifacts.py](test_artifacts.py) | 分析入口保持原始数据不变；递归定位压缩 trace；失败运行不创建空分析目录；派生文件写入 analysis/ | 临时构造的小数据与本地分析脚本 |
| [test_common.py](test_common.py) | 重复轮次聚合、GPU/端口参数读取、监控失败后清理服务、共享输入归属、冻结请求及源码 hash | 部分测试使用项目冻结输入和已记录运行 |
| [test_ownership.py](test_ownership.py) | 服务实验拥有本地入口及配置；融合消融摘要与原始配对计时一致 | 实验计划、输入及已记录消融数据 |
| [check_project_layout.py](check_project_layout.py) | 独立扫描三层实际目录，核对编排清单、脚本、README、运行说明、源码语法和本地链接 | 项目文件；实验清单唯一来源为 tools/experiments.json |
| [validate_results.py](validate_results.py) | 从已记录原始请求独立重算工作量、吞吐/延迟、质量和比较结论，输出来源 hash | 脚本中 RUNS 明确指定的 pairdot、独立请求和图模式运行，以及相关数值验证记录 |

## 执行方式

在项目根目录、激活项目环境后执行。单元测试需要 numpy、aiohttp；结构检查及数值核验使用 Python 标准库。

```bash
python tests/check_project_layout.py
python -m unittest discover -s tests -v
python tests/validate_results.py
```

只检查存储与分析边界时：

```bash
python -m unittest discover -s tests -p test_artifacts.py -v
```

默认审计输出在被忽略的 `.cache/checks/results/`；可指定临时目录：

```bash
python tests/validate_results.py --output /tmp/vllm-result-audit
```

输出包含 RESULTS.md（数值索引）、verification.json（核验结论与范围）、artifact-manifest.json（来源文件大小及 hash）。这些是按需生成的检查结果，不放在 tests/ 源码目录。Python 自动生成的 __pycache__/ 也不提交。

## 范围与失败含义

16 项单元测试中有少量读取已有数据的回归检查，因此完整测试需要仓库中的冻结输入和对应 runs/ 记录；仅下载源码或删除这些记录会导致相应检查失败，不能据此认定统计逻辑出错。临时数据测试可按上述文件单独运行。

数值审计只核验脚本指定的已有结果，不代表所有实验均已重测。结构检查覆盖全部实验目录。缺失文件、路径错误或数值不一致时，检查返回非零退出码，GitHub CI 据此判定失败。GPU 数值、性能及完整质量验证仍由各实验的 validate/run 等入口执行，见[复现编排说明](../tools/README.md)。

## 全流程编排检查

`test_reproduction.py` 检查全部实验目录覆盖、依赖排序与环检测，以及新运行选择和失败状态拒绝。随 `python -m unittest discover -s tests` 在 CPU 上执行；不启动 GPU 测量。
