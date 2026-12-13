"""Serialize all GPU followups after the controlled application experiment."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('reference', type=Path)
args = p.parse_args()
ref = args.reference.resolve()
deadline = time.monotonic() + 3600
while not _artifacts.exists(ref / 'status.json'):
    if _artifacts.exists(ref / 'failure.json'):
        raise RuntimeError('Reference experiment failed; followups not started')
    if time.monotonic() > deadline:
        raise TimeoutError('Reference did not complete')
    time.sleep(2)
assert json.loads(_artifacts.read_text(ref / 'status.json'))['status'] == 'completed'
gpu = json.loads(_artifacts.read_text(ref / 'environment.json'))['gpu']
env = {**os.environ, 'GPU_INDEX': gpu}

def run(command, extra=None):
    print('Starting followup', command, flush=True)
    subprocess.run([sys.executable, *command], cwd=ROOT, env={**env, **(extra or {})}, check=True)
base_ref = ref
balanced_folder = ROOT / 'application/experiments/runtime_policies/runs/balanced'
before_balanced = set(_artifacts.iter_files(balanced_folder)) if _artifacts.exists(balanced_folder) else set()
balanced_plan = json.loads(_artifacts.read_text(ROOT / 'application/experiments/runtime_policies/plan_balanced.json'))
balanced_plan['reference_run'] = str(ref)
balanced_plan_path = ROOT / 'application/experiments/runtime_policies/followup-balanced-plan.json'
_artifacts.write_text(balanced_plan_path, json.dumps(balanced_plan, indent=2))
run(['application/experiments/runtime_policies/run.py'], {'PORT': '18885', 'EXPERIMENT_PLAN': str(balanced_plan_path), 'EXPERIMENT_OUTPUT': str(balanced_folder)})
created = set(_artifacts.iter_files(balanced_folder)) - before_balanced
assert len(created) == 1
balanced = next(iter(created))
ref = balanced
for script in ['analyze.py', 'audit.py', 'plot.py']:
    run(['application/experiments/runtime_policies/' + script, str(ref)])
run(['microarchitecture/experiments/block_table_transfer/run.py'])
run(['system_software/experiments/numa_vllm/prepare.py', str(ref), '--gpu', gpu])
plan_path = ROOT / 'system_software/experiments/numa_vllm/followup-plan.json'
run(['system_software/experiments/numa_vllm/run.py'], {'PORT': '18883', 'EXPERIMENT_PLAN': str(plan_path), 'EXPERIMENT_OUTPUT': str(ROOT / 'system_software/experiments/numa_vllm/runs')})
run(['application/experiments/runtime_policies/quality_run.py'], {'PORT': '18884'})
_artifacts.write_text(base_ref / 'followups.json', json.dumps({'balanced_run': str(balanced), 'numa_reference': str(ref), 'status': 'completed'}, indent=2))
print('All serialized followups completed', flush=True)
