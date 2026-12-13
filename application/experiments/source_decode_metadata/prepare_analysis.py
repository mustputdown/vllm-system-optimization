"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    data = inputs.read("unit-results.json")
    rows = [{k: r[k] for k in ("batch", "before_median_us", "after_median_us", "raw_us")} for r in data["measurements"]]
    inputs.write("measurement-summary.json", {"cases": data["cases"], "all_equal": data["all_equal"], "measurements": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
