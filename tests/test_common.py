"""Regression checks for aggregation, resource settings and source provenance."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common.analysis import aggregate, write_aggregates
from common.provenance import record_source_hashes
from common.resources import gpu_empty, metrics

ROOT = Path(__file__).resolve().parents[1]


class CommonTests(unittest.TestCase):
    def test_aggregation_matches_recorded_results(self):
        for experiment, tag in (
            ("pairdot", "20261211T071724Z"),
            ("pairdot_holdout", "20261211T073529Z"),
            ("graph_modes", "20261211T091537Z"),
        ):
            with self.subTest(experiment=experiment):
                folder = ROOT / "application/experiments" / experiment / "runs" / tag
                rows = json.loads((folder / "raw/progress.json").read_text())
                expected = json.loads((folder / "analysis/aggregate.json").read_text())
                self.assertEqual(aggregate(rows), expected)
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory)
                    write_aggregates(output, rows)
                    self.assertEqual(json.loads((output / "aggregate.json").read_text()), expected)

    def test_empty_analysis_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(ValueError):
                write_aggregates(output, [])
            self.assertEqual(list(output.iterdir()), [])

    def test_import_requires_no_gpu_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            importlib.reload(importlib.import_module("common.runner"))
            for name in ("pairdot", "graph_modes", "runtime_policies"):
                importlib.import_module(f"application.experiments.{name}.run")

    def test_gpu_checks_read_current_environment(self):
        def output(command, **kwargs):
            self.assertEqual(command[command.index("-i") + 1], os.environ["GPU_INDEX"])
            return "" if "--query-compute-apps=pid" in command else "0, 0"

        with patch("common.resources.subprocess.check_output", side_effect=output):
            with patch("common.resources.time.sleep"):
                for gpu in ("2", "3"):
                    with patch.dict(os.environ, {"GPU_INDEX": gpu}):
                        gpu_empty()

    def test_metrics_read_current_port(self):
        raw = "\n".join(
            f"vllm:{name} 0"
            for name in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "num_preemptions_total")
        ).encode()
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value.read.return_value = raw
        with patch("common.resources.urllib.request.urlopen", return_value=response) as open_url:
            with patch.dict(os.environ, {"PORT": "19999"}):
                _, parsed = metrics()
            self.assertEqual(open_url.call_args.args[0], "http://127.0.0.1:19999/metrics")
            self.assertEqual(parsed["num_requests_running"], 0)

    def test_monitor_start_failure_cleans_up_server(self):
        from common import runner
        from unittest.mock import MagicMock
        server = MagicMock()
        server.pid = 12345
        with tempfile.TemporaryDirectory() as directory:
            settings = {"GPU_INDEX": "2", "PORT": "19998", "EXPERIMENT_OUTPUT": directory}
            with patch.dict(os.environ, settings):
                with patch.object(runner, "gpu_empty"), patch.object(runner.socket, "socket"):
                    with patch.object(runner.subprocess, "run"), patch.object(runner, "group_stop") as stop:
                        with patch.object(runner.subprocess, "Popen", side_effect=[server, RuntimeError("monitor unavailable")]):
                            with self.assertRaisesRegex(RuntimeError, "monitor unavailable"):
                                runner.run_experiment(ROOT / "application/experiments/graph_modes")
                        stop.assert_any_call(server)
            run = next(Path(directory).iterdir())
            self.assertIn("monitor unavailable", (run / "raw/failure.json").read_text())
            self.assertFalse((run / "raw/status.json").exists())
            self.assertEqual(json.loads((run / "raw/plan.json").read_text())["phases"][0]["name"], "baseline_before")

    def test_shared_inputs_have_one_owner(self):
        from common.datasets import experiment_inputs
        names = ("bf16_fusion", "bf16_fusion_dynamic", "pairdot", "graph_modes")
        owners = {experiment_inputs(name).workloads for name in names}
        self.assertEqual(len(owners), 1)
        for name in names:
            self.assertFalse((ROOT / "application/experiments" / name / "workloads.json").exists())
        for name in (*names, "runtime_policies", "bf16_matrix", "pairdot_holdout"):
            inputs = experiment_inputs(name)
            self.assertTrue(inputs.workloads.is_file())
            self.assertTrue(inputs.manifest.is_file())

    def test_frozen_requests_match_original_run(self):
        from common.datasets import experiment_inputs
        examples = (
            ("pairdot", "20261211T071724Z"),
            ("graph_modes", "20261211T091537Z"),
            ("pairdot_holdout", "20261211T073529Z"),
        )
        for name, run in examples:
            with self.subTest(experiment=name):
                expected = ROOT / "application/experiments" / name / "runs" / run / "raw/workloads.json"
                self.assertEqual(experiment_inputs(name).workloads.read_bytes(), expected.read_bytes())

    def test_shared_sharegpt_matches_declared_source_hash(self):
        directory = ROOT / "data/prepared/sharegpt"
        manifest = json.loads((directory / "manifest.json").read_text())
        dataset = directory / "sharegpt_baseline.json"
        self.assertEqual(hashlib.sha256(dataset.read_bytes()).hexdigest(), manifest["dataset_sha256"])

    def test_source_manifest_uses_current_shared_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            record_source_hashes(directory)
            base = ROOT
            manifest = json.loads((Path(directory) / "source-hashes.json").read_text())
            self.assertFalse((Path(directory) / "shared-code").exists())
            paths = {entry["source"] for entry in manifest}
            self.assertIn("common/runner.py", paths)
            self.assertIn("common/resources.py", paths)
            for entry in manifest:
                self.assertEqual(hashlib.sha256((base / entry["source"]).read_bytes()).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main()
