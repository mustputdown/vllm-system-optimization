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
    rows = []
    for r in data["rows"]:
        result = {k: r[k] for k in ("pattern", "median_saved_ns_per_call", "estimated_saved_ms_per_29piece_step")}
        result["base_median_ns"] = statistics.median(p["base"] for p in r["pairs_ns_per_call"])
        result["candidate_median_ns"] = statistics.median(p["candidate"] for p in r["pairs_ns_per_call"])
        rows.append(result)
    inputs.write("cache-summary.json", {"rows": rows, "behavior_checks": data["behavior_checks"], "capture_transition_checked": data["capture_transition_checked"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
