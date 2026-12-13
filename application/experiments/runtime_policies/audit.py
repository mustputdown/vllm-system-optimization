"""Audit fixed work, interference and CPU/class records for a runtime-policy run."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.service_analysis import audit_service
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit_service(parser.parse_args().run)
