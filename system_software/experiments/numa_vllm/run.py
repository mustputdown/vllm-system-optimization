"""Launch the service protocol declared in the adjacent experiment plan."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.runner import run_experiment
if __name__ == "__main__":
    run_experiment(Path(__file__).resolve().parent)
