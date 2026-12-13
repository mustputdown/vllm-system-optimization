"""Continue serially with a non-specialized activation and explicit reference."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--reference-run', required=True, type=Path)
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--wait', action='store_true')
p.add_argument('--port', type=int, default=18882)
a = p.parse_args()
ref = a.reference_run.resolve()
report = _artifacts.analysis_directory(ref) / 'summary.json'
if a.wait:
    deadline = time.monotonic() + 3600
    while not _artifacts.exists(report):
        if _artifacts.exists(ref / 'failure.json'):
            raise RuntimeError('Reference service experiment failed')
        if time.monotonic() > deadline:
            raise TimeoutError('Reference followup did not complete')
        time.sleep(2)
assert _artifacts.exists(report) and json.loads(_artifacts.read_text(ref / 'status.json'))['status'] == 'completed'
env = {**os.environ, 'GPU_INDEX': str(a.gpu), 'PORT': str(a.port)}

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, env=env, check=True)
run('application/experiments/source_bf16_fusion_dynamic/build.py')
run('application/experiments/source_bf16_fusion_dynamic/validate.py')
plan = json.loads(_artifacts.read_text(ROOT / 'application/experiments/bf16_fusion_dynamic/plan.json'))
plan['reference_run'] = str(ref)
folder = ROOT / 'application/experiments/bf16_fusion_dynamic/runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', prefix='bf16-dynamic-plan-', delete=False) as f:
    json.dump(plan, f, indent=2)
    path = Path(f.name)
try:
    env['EXPERIMENT_PLAN'] = str(path)
    run('application/experiments/bf16_fusion_dynamic/run.py')
finally:
    path.unlink(missing_ok=True)
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
trial = created.pop()
_artifacts.write_text(ref / 'dynamic-followup.json', json.dumps({'path': str(trial), 'historical_reference': False, 'change': 'activation TOTAL runtime, do_not_specialize; unchanged fused matrix kernel'}, indent=2))
run('application/experiments/bf16_fusion_dynamic/summarize.py', trial)
run('application/experiments/bf16_fusion/plot.py', _artifacts.run_directory(trial))
print('Dynamic followup completed', trial, flush=True)
