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
    write_service_results(args.run, '逐张量与逐通道 FP8 服务验证', '分别比较 FP8 张量尺度、通道尺度与 BF16 恢复；质量与吞吐分别判断。 p95 为逐轮分位数的均值；未完成恢复阶段时只能解释已有记录。')
