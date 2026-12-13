"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    if not (inputs.raw / "progress.json").exists():
        data = inputs.read("unit-results.json")
        checks = [{"case": r["case"], "passed": r["passed"]} for r in data["checks"]]
        rows = [{k: r[k] for k in ("batch", "variant", "mean_ms", "dtype", "vocab")} for r in data["timings"]
                if r["dtype"] == "torch.bfloat16" and r["vocab"] == 152064]
        inputs.write("measurement-summary.json", {"timings": rows, "checks": checks})
    else:
        rows = inputs.read("progress.json")
        inputs.write("window-summary.json", [{"phase": r["phase"], "output_throughput": r["output_throughput"]} for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
