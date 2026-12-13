"""Real-weight BF16 GEMM screen: backend/layout, with a >L2 weight working set."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import json
import os
from pathlib import Path
import sys
import time
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
GPU = os.environ['GPU_INDEX']
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import torch
import torch.nn.functional as F
from safetensors import safe_open
from microarchitecture.experiments.decode_profile.calibrate import timed
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(RUN, parents=True)
print(RUN, flush=True)
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
index = json.loads(_artifacts.read_text(MODEL / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(MODEL / index[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda()

def weights(kind, i):
    prefix = f'model.layers.{i}.'
    if kind == 'qkv':
        w = torch.cat([load(prefix + f'self_attn.{x}_proj.weight') for x in ['q', 'k', 'v']])
        b = torch.cat([load(prefix + f'self_attn.{x}_proj.bias') for x in ['q', 'k', 'v']])
        return (w, b)
    if kind == 'out':
        return (load(prefix + 'self_attn.o_proj.weight'), None)
    if kind == 'up':
        return (torch.cat([load(prefix + f'mlp.{x}_proj.weight') for x in ['gate', 'up']]), None)
    if kind == 'down':
        return (load(prefix + 'mlp.down_proj.weight'), None)
    return (load('lm_head.weight'), None)
torch.manual_seed(20261211)
torch.backends.cuda.matmul.allow_tf32 = False
if os.environ.get('STRICT_ACCUMULATE') == '1':
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
rows = []
metadata = {'gpu': GPU, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(), 'bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, 'seed': 20261211, 'dtype': 'bfloat16', 'note': 'Rotating real weights; transpose is bit preserving; library may choose a different accumulation order.'}
_artifacts.write_text(RUN / 'environment.json', json.dumps(metadata, indent=2))
record_source_hashes(RUN, sources=[Path(__file__)])
for kind in ['up', 'down', 'out', 'qkv', 'lm_head']:
    count = 1 if kind == 'lm_head' else 3
    pairs = [weights(kind, i) for i in range(count)]
    native = [w for w, b in pairs]
    biases = [b for w, b in pairs]
    transposed = [w.t().contiguous().t() for w in native]
    assert all((torch.equal(a, b) for a, b in zip(native, transposed)))
    n, k = native[0].shape
    for m in [1, 8, 32, 64, 128, 256, 512, 1024, 2048]:
        if kind == 'lm_head' and m > 256:
            continue
        check_gpu_ownership(os.getpid())
        x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
        torch.backends.cuda.preferred_blas_library('cublas')
        reference = F.linear(x, native[0], biases[0])
        for backend, layout in [('cublas', 'native'), ('cublaslt', 'native'), ('cublaslt', 'transposed'), ('cublas', 'transposed')]:
            torch.backends.cuda.preferred_blas_library(backend)
            ws = native if layout == 'native' else transposed
            y = F.linear(x, ws[0], biases[0])
            diff = y.float() - reference.float()
            error = {'equal_fraction': float((y == reference).float().mean()), 'max_abs_error': float(diff.abs().max()), 'nrmse_vs_baseline': float((diff.square().mean() / reference.float().square().mean()).sqrt())}

            def cycle():
                return [F.linear(x, w, b) for w, b in zip(ws, biases)]
            t = timed(cycle, repeats=21)
            for metric in ['median_ms', 'min_ms', 'max_ms']:
                t[metric] /= count
            row = {'kind': kind, 'm': m, 'k': k, 'n': n, 'backend': backend, 'layout': layout, 'weight_count': count, 'working_set_bytes': count * n * k * 2, **t, **error}
            rows.append(row)
        _artifacts.write_text(RUN / 'measurements.json', json.dumps({'environment': metadata, 'rows': rows}, indent=2))
        group = rows[-4:]
        base = group[0]['median_ms']
        best = min(group, key=lambda r: r['median_ms'])
        print(kind, m, 'base', round(base, 4), 'best', best['backend'], best['layout'], round(best['median_ms'], 4), 'speedup', round(base / best['median_ms'], 3), flush=True)
        del x, reference, y, diff
    del pairs, native, transposed, biases, ws
    torch.cuda.empty_cache()
_artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'cases': len(rows)}, indent=2))
print('Finished', RUN, flush=True)
