"""Serial full reproduction: attribution, source screen, heldout, service gates."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse, datetime, hashlib, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--holdout-gpu', type=int)
p.add_argument('--diagnostics-only', action='store_true')
a = p.parse_args()
tag = _artifacts.raw_directory(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
env = {**os.environ, 'GPU_INDEX': str(a.gpu), 'PORT': '18886', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_CACHE_ROOT': str(ROOT / '.cache/matrix-coverage-reproductions' / tag)}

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
run('application/experiments/source_bf16_fusion_dynamic/build.py')
run('application/experiments/matrix_census/build.py')
diagnostic = new_result('microarchitecture/experiments/matrix_coverage/run.py', 'microarchitecture/experiments/matrix_coverage/runs')
run('microarchitecture/experiments/matrix_coverage/analyze.py', diagnostic)
run('microarchitecture/experiments/matrix_coverage/cpu_analysis.py', diagnostic)
run('microarchitecture/experiments/matrix_coverage/summarize.py', diagnostic)
if a.diagnostics_only:
    print('Diagnostic completed', diagnostic)
    sys.exit(0)
screen = new_result('microarchitecture/experiments/matrix_coverage/pairdot_screen.py', 'microarchitecture/experiments/matrix_coverage/runs/pairdot')
data = json.loads(_artifacts.read_text(screen / 'measurements.json'))
route = {'environment': data['environment'], 'points': {str(r['m']): r['selected']['config'] for r in data['rows']}, 'source': str(screen / 'measurements.json'), 'rule': 'nearest M anchor; ties lower; 32<=M<=2048; no request labels', 'default_enabled': False}
_artifacts.write_text(ROOT / 'application/experiments/data/pairdot/routing.json', json.dumps(route, indent=2))
run('application/experiments/source_bf16_pairdot/build.py')
validation = new_result('application/experiments/source_bf16_pairdot/validate.py', 'application/experiments/source_bf16_pairdot/runs/validation')
assert json.loads(_artifacts.read_text(validation / 'results.json'))['all_heldout_speedups_ge_0_98'], 'Held-out regression: do not automatically proceed'
env['PORT'] = '18884'
trial = new_result('application/experiments/pairdot/run.py', 'application/experiments/pairdot/runs')
_artifacts.write_text(trial / 'study-context.json', json.dumps({'diagnostic': str(diagnostic), 'screen': str(screen), 'validation': str(validation)}, indent=2))
run('application/experiments/pairdot/summarize.py', trial)
run('application/experiments/pairdot/plot.py', _artifacts.run_directory(trial))
run('application/experiments/pairdot_holdout/prepare.py')
if a.holdout_gpu is not None:
    env['GPU_INDEX'] = str(a.holdout_gpu)
run('tools/run_pairdot_holdout.py', trial)
run('application/experiments/pairdot/finalize.py', trial)
print('Completed', trial, flush=True)
