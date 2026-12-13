from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--gpu', required=True)
p.add_argument('--reuse-tuning', action='store_true')
args = p.parse_args()
env = {**os.environ, 'GPU_INDEX': args.gpu, 'PORT': '18887'}
for k in ['VLLM_CHANNEL_FP8', 'VLLM_LOCAL_BLOCK_TABLE', 'VLLM_LOCAL_BF16_GEMM', 'VLLM_ADAPTIVE_BUDGET', 'EXPERIMENT_PLAN', 'EXPERIMENT_OUTPUT']:
    env.pop(k, None)

def run(script, *rest):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, rest)], cwd=ROOT, env=env, check=True)
run('application/experiments/bf16_matrix/prepare.py')
if not args.reuse_tuning:
    run('microarchitecture/experiments/bf16_gemm/autotune.py')
run('application/experiments/source_bf16_gemm/build.py')
run('application/experiments/source_bf16_gemm/validate.py')
folder = ROOT / 'application/experiments/bf16_matrix/runs'
before = set(_artifacts.iter_files(folder)) if _artifacts.exists(folder) else set()
run('application/experiments/bf16_matrix/run.py')
created = set(_artifacts.iter_files(folder)) - before
assert len(created) == 1
ref = next(iter(created))
run('tools/run_bf16_matrix_followup.py', ref)
diag = json.loads(_artifacts.read_text(ref / 'diagnosis.json'))['path']
run('microarchitecture/experiments/bf16_gemm/analyze_launches.py', diag)
run('application/experiments/bf16_matrix/summarize.py', ref)
run('application/experiments/bf16_matrix/plot.py', _artifacts.run_directory(ref))
print('Study complete', ref)
