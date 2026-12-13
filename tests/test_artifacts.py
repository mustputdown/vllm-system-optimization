"""Verify the actual run storage contract and the offline analysis entry point."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from common import artifacts

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_analysis_cli_preserves_raw(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "runs/20261213T010203Z"
            raw = run / "raw"
            raw.mkdir(parents=True)
            rows = [
                {"phase": "baseline_before", "workload": "decode1",
                 "repeat": repeat, "output_token_throughput": value,
                 "p95_ttft_ms": 20.0, "p95_tpot_ms": 10.0,
                 "p95_e2e_ms": 100.0, "preemptions": 0}
                for repeat, value in [(1, 10.0), (2, 14.0)]
            ]
            source = raw / "progress.json"
            source.write_text(json.dumps(rows))
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            script = ROOT / "application/experiments/pairdot/analyze.py"
            subprocess.run([sys.executable, str(script), str(run)], check=True, capture_output=True)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)
            groups = json.loads((run / "analysis/aggregate.json").read_text())
            self.assertEqual(groups[0]["output_token_throughput"], 12.0)
            self.assertTrue((run / "analysis/README.md").exists())
            self.assertFalse((raw / "aggregate.json").exists())
            self.assertFalse((run / "aggregate.json").exists())

    def test_recursive_trace_lookup_uses_raw(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "runs/20261213T010203Z"
            trace = run / "raw/traces/batch-1/trace.json.gz"
            trace.parent.mkdir(parents=True)
            with gzip.open(trace, "wt") as stream:
                json.dump({"traceEvents": []}, stream)
            found = list(artifacts.rglob_files(run / "traces", "*.json.gz"))
            self.assertEqual(found, [trace])
            with gzip.open(found[0], "rt") as stream:
                self.assertEqual(json.load(stream), {"traceEvents": []})

    def test_failure_record_does_not_create_analysis(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "runs/20261213T010203Z"
            artifacts.write_text(run / "failure.json", '{"error":"startup failed"}')
            self.assertTrue((run / "raw/failure.json").is_file())
            self.assertTrue((run / "raw/README.md").is_file())
            self.assertFalse((run / "analysis").exists())

    def test_derived_phase_directory_and_file_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "runs/20261213T010203Z"
            artifacts.write_text(run / "baseline/analysis.json", '{"steps":3}')
            expected = run / "analysis/baseline/analysis.json"
            self.assertTrue(expected.exists())
            self.assertEqual(artifacts.read_text(run / "baseline/analysis.json"), '{"steps":3}')
            self.assertEqual(list(artifacts.glob_files(run, "*/analysis.json")), [expected])
            self.assertEqual(list(artifacts.glob_files(run / "raw", "*/analysis.json")), [expected])


if __name__ == "__main__":
    unittest.main()
