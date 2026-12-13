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
    if "fusion-ablation" in run.parts:
        rows = [{"m": r["m"], "unfused_median_us": statistics.median(r["paired_ms"]["unfused"]) * 1000,
                 "fused_median_us": statistics.median(r["paired_ms"]["fused"]) * 1000,
                 "intermediate_write_read_bytes_eliminated_per_layer": r["intermediate_write_read_bytes_eliminated_per_layer"]}
                for r in data["rows"]]
    elif "precision" in run.parts:
        fields = ("kind", "layout", "backend", "reduced_precision_allowed", "m", "nrmse_fp32")
        rows = [{k: r[k] for k in fields} for r in data["rows"] if r["kind"] == "up" and r["layout"] == "native"]
    else:
        raise ValueError("Expected a precision or fusion-ablation run")
    inputs.write("measurement-summary.json", {"rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
