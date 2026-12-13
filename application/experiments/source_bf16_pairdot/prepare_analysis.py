"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    data = inputs.read("results.json")
    numeric = [{"m": r["m"], "nrmse": r["nrmse"]} for r in data["numeric"]]
    performance = [{"m": r["m"], "speedup": r["speedup"]} for r in data["performance"]]
    inputs.write("validation-summary.json", {"numeric": numeric, "performance": performance,
                  "max_nrmse": max(r["nrmse"] for r in numeric), "minimum_speedup": min(r["speedup"] for r in performance)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
