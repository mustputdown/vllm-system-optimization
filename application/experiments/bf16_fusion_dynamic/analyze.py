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
    write_service_results(args.run, '动态激活修正后的 BF16 融合', '固定动态参数后复测融合；与初版比较时分别使用各自原版对照，不混算窗口。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。')
