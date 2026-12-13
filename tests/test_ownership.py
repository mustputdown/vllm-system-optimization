"""Check experiment ownership, configuration and report input boundaries."""
from pathlib import Path
import hashlib
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OwnershipTests(unittest.TestCase):
    def test_service_studies_have_local_entry_and_configuration(self):
        configurations = list(ROOT.glob('*/experiments/*/experiment.json'))
        self.assertEqual(len(configurations), 9)
        for config in configurations:
            base = config.parent
            with self.subTest(experiment=base.name):
                self.assertTrue((base / 'run.py').is_file())
                self.assertTrue((base / 'analyze.py').is_file())
                data = (base / json.loads(config.read_text())['inputs']).resolve()
                self.assertTrue((data / 'workloads.json').is_file())
                for plan_file in base.glob('*plan*.json'):
                    plan = json.loads(plan_file.read_text())
                    for phase in plan['phases']:
                        service = phase['service']
                        self.assertTrue((ROOT / service['overlay']).is_dir())
                        self.assertIn('VLLM_POLICY_LOG', service['environment'])
                        if phase.get('pairdot'):
                            self.assertIn('PAIRDOT_FROZEN', service['startup_markers'])
                        if phase.get('bf16_tuned'):
                            self.assertIn('BF16_TUNED_GEMM', service['startup_markers'])


    def test_derived_summaries_match_raw_paired_timings(self):
        run = ROOT / 'microarchitecture/experiments/bf16_gemm/runs/fusion-ablation/20261211T030304Z'
        raw = json.loads((run / 'raw/measurements.json').read_text())['rows']
        analyzed = json.loads((run / 'analysis/measurement-summary.json').read_text())['rows']
        import statistics
        self.assertEqual(len(raw), len(analyzed))
        for before, after in zip(raw, analyzed):
            self.assertEqual(after['m'], before['m'])
            self.assertEqual(after['unfused_median_us'], statistics.median(before['paired_ms']['unfused']) * 1000)
            self.assertEqual(after['fused_median_us'], statistics.median(before['paired_ms']['fused']) * 1000)
        sources = json.loads((run / 'analysis/input-sources.json').read_text())
        self.assertEqual(sources['measurement-summary.json'][0]['sha256'], hashlib.sha256((run / 'raw/measurements.json').read_bytes()).hexdigest())



if __name__ == '__main__':
    unittest.main()
