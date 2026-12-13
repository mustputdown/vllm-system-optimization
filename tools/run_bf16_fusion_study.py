"""Serial reproduction with existing local model/data/Conda dependencies."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse, datetime, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--skip-screen', action='store_true', help='Use the frozen tile without repeating development screening')
p.add_argument('--reuse-compiler-cache', action='store_true', help='Warm-cache study; may hide first-revision live JIT cost')
a = p.parse_args()
env = {**os.environ, 'GPU_INDEX': str(a.gpu), 'PORT': '18880', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
if not a.reuse_compiler_cache:
    env['VLLM_CACHE_ROOT'] = str(ROOT / '.cache/bf16-fusion-reproductions' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))

def run(relative, *args):
    subprocess.run([sys.executable, str(ROOT / relative), *map(str, args)], cwd=ROOT, env=env, check=True)
run('application/experiments/source_bf16_fusion/build.py')
if not a.skip_screen:
    run('microarchitecture/experiments/bf16_gemm/fusion_screen.py')
run('application/experiments/source_bf16_fusion/validate.py')
folder = ROOT / 'application/experiments/bf16_fusion/runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
run('application/experiments/bf16_fusion/run.py')
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
trial = created.pop()
assert json.loads(_artifacts.read_text(trial / 'status.json'))['status'] == 'completed'
folder = ROOT / 'microarchitecture/experiments/bf16_gemm/runs/fusion-ablation'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
run('microarchitecture/experiments/bf16_gemm/fusion_ablation.py')
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
_artifacts.write_text(trial / 'ablation.json', json.dumps({'path': str(created.pop())}, indent=2))
run('application/experiments/bf16_fusion/summarize.py', trial)
run('application/experiments/bf16_fusion/plot.py', _artifacts.run_directory(trial))
run('tools/run_dynamic_fusion.py', '--reference-run', trial, '--gpu', a.gpu)
run('application/experiments/bf16_fusion/finalize.py', trial)
print('Completed', trial, flush=True)
