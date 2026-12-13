"""Serialize channelwise-source evaluation after the earlier followups."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'system_software/experiments/source_channel_fp8'
ref = Path(sys.argv[1]).resolve()
deadline = time.monotonic() + 5400
while not _artifacts.exists(ref / 'followups.json'):
    if time.monotonic() > deadline:
        raise TimeoutError('Earlier serialized followups did not finish')
    time.sleep(2)
follow = json.loads(_artifacts.read_text(ref / 'followups.json'))
assert follow['status'] == 'completed'
gpu = json.loads(_artifacts.read_text(ref / 'environment.json'))['gpu']
env = {**os.environ, 'GPU_INDEX': gpu}

def run(script, *args, extra=None):
    print('Starting channel study', script, flush=True)
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, env={**env, **(extra or {})}, check=True)
run('system_software/experiments/source_channel_fp8/build.py')
run('system_software/experiments/source_channel_fp8/validate_gpu.py')
numa_candidates = []
for p in _artifacts.iter_files(ROOT / 'system_software/experiments/numa_vllm/runs'):
    if not _artifacts.exists(p / 'status.json') or not _artifacts.exists(p / 'reference.json'):
        continue
    if json.loads(_artifacts.read_text(p / 'reference.json'))['path'] == follow['balanced_run']:
        numa_candidates.append(p)
assert numa_candidates
before_ref = sorted(numa_candidates)[-1]
plan = json.loads((HERE / 'plan.json').read_text())
plan['reference_run'] = str(before_ref)
plan_path = HERE / 'plan.json'
_artifacts.write_text(plan_path, json.dumps(plan, indent=2))
folder = HERE / 'runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
run('system_software/experiments/source_channel_fp8/run.py', extra={'EXPERIMENT_PLAN': str(plan_path), 'EXPERIMENT_OUTPUT': str(folder), 'PORT': '18886'})
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
result = next(iter(created))
run('system_software/experiments/source_channel_fp8/analyze.py', result)
run('system_software/experiments/source_channel_fp8/summarize.py', result)
run('system_software/experiments/source_channel_fp8/plot.py', result)
_artifacts.write_text(ref / 'channel-followup.json', json.dumps({'status': 'completed', 'path': str(result)}, indent=2))
print('Channel study completed', result, flush=True)
