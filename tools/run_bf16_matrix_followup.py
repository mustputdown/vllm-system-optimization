"""Wait for the formal trial, then serialize its independent CUDA diagnosis."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ref = Path(sys.argv[1]).resolve()
deadline = time.monotonic() + 5400
while not _artifacts.exists(ref / 'status.json'):
    if _artifacts.exists(ref / 'failure.json'):
        raise RuntimeError('Formal study failed; do not run diagnosis')
    if time.monotonic() > deadline:
        raise TimeoutError('Formal study did not complete')
    time.sleep(2)
assert json.loads(_artifacts.read_text(ref / 'status.json'))['status'] == 'completed'
folder = ROOT / 'microarchitecture/experiments/bf16_gemm/runs/service-traces'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
subprocess.run([sys.executable, str(ROOT / 'microarchitecture/experiments/bf16_gemm/profile_service.py')], cwd=ROOT, env={**os.environ, 'GPU_INDEX': json.loads(_artifacts.read_text(ref / 'environment.json'))['gpu'], 'PORT': '18888'}, check=True)
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
_artifacts.write_text(ref / 'diagnosis.json', json.dumps({'path': str(next(iter(created))), 'performance_data_included': False}, indent=2))
print('Diagnosis completed', flush=True)
