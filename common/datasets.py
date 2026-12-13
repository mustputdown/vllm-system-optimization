"""Resolve frozen input locations declared by experiment-local configuration."""
from dataclasses import dataclass
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class ExperimentInputs:
    workloads: Path
    manifest: Path


def experiment_inputs(experiment_dir):
    directory = Path(experiment_dir)
    if not directory.is_dir():
        candidates = [p.parent for p in ROOT.glob("*/experiments/" + str(directory) + "/experiment.json")]
        if len(candidates) != 1:
            raise ValueError(f"Expected one experiment configuration: {directory}")
        directory = candidates[0]
    config = json.loads((directory / "experiment.json").read_text())
    data = (directory / config["inputs"]).resolve()
    return ExperimentInputs(data / "workloads.json", data / "workload-manifest.json")
