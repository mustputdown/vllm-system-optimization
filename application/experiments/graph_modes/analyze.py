"""Analyze this study's fixed-work service records."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.service_analysis import write_service_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    write_service_results(args.run, '原版与应用优化下的分段/完整图对照', '区分完整图独立收益、应用优化上的增量与最终组合收益。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。')
