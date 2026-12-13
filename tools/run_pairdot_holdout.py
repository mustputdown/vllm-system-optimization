"""Serialize the held-out protocol after the development service trial."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
reference = Path(sys.argv[1]).resolve()
deadline = time.monotonic() + 3600
while not _artifacts.exists(reference / 'status.json'):
    if _artifacts.exists(reference / 'failure.json'):
        raise RuntimeError('Development trial failed; no heldout execution')
    if time.monotonic() > deadline:
        raise TimeoutError('Development trial timeout')
    time.sleep(2)
assert json.loads(_artifacts.read_text(reference / 'status.json'))['status'] == 'completed'
folder = ROOT / 'application/experiments/pairdot_holdout/runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
env = {**os.environ, 'PORT': '18890'}
subprocess.run([sys.executable, str(ROOT / 'application/experiments/pairdot_holdout/run.py')], cwd=ROOT, env=env, check=True)
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
_artifacts.write_text(reference / 'holdout.json', json.dumps({'path': str(created.pop()), 'fresh_measurements': True, 'no_retuning': True}, indent=2))
print('Heldout completed', flush=True)
