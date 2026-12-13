"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    found = False
    for phase in sorted(inputs.raw.iterdir()):
        if not phase.is_dir() or not (phase / "quality.json").exists():
            continue
        data = inputs.read(phase.name + "/quality.json")
        inputs.write(phase.name + "/quality-summary.json", {"correct": data["correct"], "n": data["n"]})
        found = True
    if not found:
        raise ValueError("No completed quality measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
