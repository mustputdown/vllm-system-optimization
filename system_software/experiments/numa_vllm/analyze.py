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
    write_service_results(args.run, 'NUMA CPU 亲和性完整服务验证', '仅调整服务自身 CPU 亲和性；本次 local/restore 与记录的前置原版来源分别解释。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。')
