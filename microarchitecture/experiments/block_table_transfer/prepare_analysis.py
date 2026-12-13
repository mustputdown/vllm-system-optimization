"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    data = inputs.read("measurements.json")
    rows = []
    for row in data["rows"]:
        if row["batch"] != 128:
            continue
        result = {k: row[k] for k in ("batch", "pattern", "mode", "median_wall_us_per_step")}
        result["median_copies_per_128_steps"] = statistics.median(row["copies_per_128_steps"])
        rows.append(result)
    inputs.write("measurement-summary.json", {"rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
