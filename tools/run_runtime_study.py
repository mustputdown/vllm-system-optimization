"""One-GPU serialized reproduction of the added study; no external AI/solver."""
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
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--port', default=18882, type=int)
args = p.parse_args()
env = {**os.environ, 'GPU_INDEX': str(args.gpu), 'PORT': str(args.port)}
for key in ['EXPERIMENT_PLAN', 'EXPERIMENT_OUTPUT', 'VLLM_CHANNEL_FP8', 'VLLM_LOCAL_BLOCK_TABLE', 'VLLM_ADAPTIVE_BUDGET', 'VLLM_TEST_FORCE_FP8_MARLIN', 'VLLM_LOCAL_SAMPLER', 'VLLM_LOCAL_METADATA']:
    env.pop(key, None)

def run(*command):
    subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)
calibration_folder = ROOT / 'system_software/experiments/numa_transfer/runs'
calibration_before = set(_artifacts.iter_files(calibration_folder)) if _artifacts.exists(calibration_folder) else set()
for script in ['system_software/experiments/source_channel_fp8/build.py', 'application/experiments/source_block_table/build.py', 'application/experiments/source_block_table/validate.py', 'application/experiments/adaptive_scheduler/validate.py', 'application/experiments/adaptive_scheduler/validate_balanced.py', 'application/experiments/runtime_policies/prepare.py', 'system_software/experiments/numa_transfer/run.py']:
    run(script)
calibration_after = set(_artifacts.iter_files(calibration_folder)) - calibration_before
if len(calibration_after) != 1:
    raise RuntimeError('Ambiguous NUMA calibration directory')
run('system_software/experiments/numa_transfer/analyze.py', str(next(iter(calibration_after))))
folder = ROOT / 'application/experiments/runtime_policies/runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
run('application/experiments/runtime_policies/run.py')
created = set(_artifacts.iter_files(folder)) - before
complete = [x for x in created if _artifacts.exists(x / 'status.json') and json.loads(_artifacts.read_text(x / 'status.json'))['status'] == 'completed']
if len(complete) != 1:
    raise RuntimeError('Cannot unambiguously select newly completed reference run')
ref = complete[0]
for script in ['analyze.py', 'audit.py']:
    run('application/experiments/runtime_policies/' + script, str(ref))
run('application/experiments/runtime_policies/plot.py', str(ref))
folders = {'numa': ROOT / 'system_software/experiments/numa_vllm/runs', 'micro': ROOT / 'microarchitecture/experiments/block_table_transfer/runs', 'quality': ROOT / 'application/experiments/runtime_policies/runs/quality'}
before_followups = {k: set(_artifacts.iter_files(v)) if _artifacts.exists(v) else set() for k, v in folders.items()}
run('tools/run_runtime_followups.py', str(ref))
results = {}
for k, v in folders.items():
    created = set(_artifacts.iter_files(v)) - before_followups[k]
    if len(created) != 1:
        raise RuntimeError('Ambiguous followup directory: ' + k)
    results[k] = next(iter(created))
run('system_software/experiments/numa_vllm/analyze.py', str(results['numa']))
balanced = json.loads(_artifacts.read_text(ref / 'followups.json'))['balanced_run']
run('application/experiments/runtime_policies/summarize.py', str(ref), str(results['numa']), str(results['micro']), str(results['quality']), str(_artifacts.analysis_directory(ref)), '--balanced', balanced)
run('tools/run_channel_fp8.py', str(ref))
run('application/experiments/runtime_policies/finalize.py', str(ref))
print('Reference run:', ref)
