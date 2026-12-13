"""System software reproduction with no global configuration changes."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse, datetime, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--diagnostics-only', action='store_true')
a = p.parse_args()
tag = _artifacts.raw_directory(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
env = {**os.environ, 'GPU_INDEX': str(a.gpu), 'PORT': '18892', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_CACHE_ROOT': str(ROOT / '.cache/graph-runtime-reproductions' / tag)}
env.pop('GRAPH_DIAG_REFERENCE', None)

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, env=env, check=True)

def new_result(script, folder):
    path = ROOT / folder
    before = set(_artifacts.iter_files(path)) if _artifacts.exists(path) else set()
    run(script)
    created = set(_artifacts.iter_files(path)) - before
    assert len(created) == 1
    return created.pop()
run('application/experiments/source_bf16_gemm/build.py')
run('application/experiments/source_bf16_pairdot/build.py')
run('application/experiments/matrix_census/build.py')
diagnostic = new_result('system_software/experiments/graph_runtime/run.py', 'system_software/experiments/graph_runtime/runs')
run('system_software/experiments/graph_runtime/analyze.py', diagnostic)
env['GRAPH_CACHE_CENSUS'] = str(diagnostic / 'baseline/steps.jsonl')
probe = new_result('system_software/experiments/graph_runtime/cache_probe.py', 'system_software/experiments/graph_runtime/runs/cache-probes')
if a.diagnostics_only:
    print('Diagnostic and source probe completed', diagnostic, probe)
    sys.exit(0)
env['PORT'] = '18894'
trial = new_result('application/experiments/graph_modes/run.py', 'application/experiments/graph_modes/runs')
_artifacts.write_text(trial / 'study-context.json', json.dumps({'diagnostic': str(diagnostic), 'cache_probe': str(probe)}, indent=2))
run('application/experiments/graph_modes/summarize.py', trial)
print('Completed', trial, flush=True)
