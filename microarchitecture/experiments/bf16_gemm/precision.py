"""Disentangle BF16 output rounding from reduced-precision intermediate reductions."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from safetensors import safe_open
P = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(P / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(P / index[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda()
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/precision' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
torch.manual_seed(20261211)
torch.backends.cuda.matmul.allow_tf32 = False
rows = []
for kind in ['up', 'down', 'out']:
    prefix = 'model.layers.4.'
    if kind == 'up':
        w = torch.cat([load(prefix + f'mlp.{p}_proj.weight') for p in ['gate', 'up']])
    else:
        w = load(prefix + ('mlp.down_proj.weight' if kind == 'down' else 'self_attn.o_proj.weight'))
    wc = w.t().contiguous().t()
    wf = w.float()
    for m in [1, 32, 64, 128, 256, 512, 2048]:
        x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device='cuda')
        torch.backends.cuda.preferred_blas_library('cublas')
        ref = F.linear(x.float(), wf)
        for reduced in [True, False]:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
            for backend in ['cublas', 'cublaslt']:
                torch.backends.cuda.preferred_blas_library(backend)
                for layout, weight in [('native', w), ('transposed', wc)]:
                    y = F.linear(x, weight).float()
                    diff = y - ref
                    rows.append({'kind': kind, 'm': m, 'reduced_precision_allowed': reduced, 'backend': backend, 'layout': layout, 'nrmse_fp32': float((diff.square().mean() / ref.square().mean()).sqrt()), 'max_abs': float(diff.abs().max())})
        check_gpu_ownership(os.getpid())
    del w, wc, wf, x, ref, y, diff
    torch.cuda.empty_cache()
_artifacts.write_text(OUT / 'measurements.json', json.dumps({'gpu': os.environ['GPU_INDEX'], 'reference': 'FP32 GEMM, TF32 disabled, exact BF16 input/weights cast to FP32', 'rows': rows}, indent=2))
print(OUT, flush=True)
for kind in ['up', 'down', 'out']:
    for m in [32, 128, 2048]:
        print(kind, m, [(r['reduced_precision_allowed'], r['backend'], r['layout'], round(r['nrmse_fp32'], 6)) for r in rows if r['kind'] == kind and r['m'] == m], flush=True)
