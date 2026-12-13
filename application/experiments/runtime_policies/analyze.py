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
    write_service_results(args.run, '静态预算、动态调度与页表服务对照', '比较固定预算、两版反馈策略及独立脏行干预；同一负载工作量保持不变。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。')
