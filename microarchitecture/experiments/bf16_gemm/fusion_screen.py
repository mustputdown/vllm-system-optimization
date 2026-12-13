"""Development screen, with rotating real weights and CUDA graph timings.

No service patch or tuning-table mutation. Fastest screening configuration is
remeasured with reversed paired ordering; this is not an independent holdout.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from safetensors import safe_open
import vllm._custom_ops as ops
from application.experiments.source_bf16_gemm.fused_swiglu import fused, compiled_activation
from microarchitecture.experiments.decode_profile.calibrate import timed
from system_software.experiments.bf16_cublaslt.lt import Lt
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/fusion' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
print(OUT, flush=True)
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
index = json.loads(_artifacts.read_text(MODEL / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(MODEL / index[name], framework='pt', device='cpu') as file:
        return file.get_tensor(name).cuda()
weights = [torch.cat([load(f'model.layers.{i}.mlp.{kind}_proj.weight') for kind in ['gate', 'up']]) for i in [9, 13, 19]]
torch.manual_seed(20261212)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.preferred_blas_library('cublas')
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
lt = Lt()
table_path = ROOT / 'data/calibration/bf16_cublaslt/tuning.json'
table = json.loads(_artifacts.read_text(table_path))
configs = [(16, 64, 32, 4, 3), (32, 64, 32, 4, 3), (64, 64, 32, 4, 3), (32, 128, 32, 8, 3), (16, 64, 64, 4, 3), (32, 64, 64, 4, 3), (32, 128, 64, 8, 3), (64, 64, 64, 8, 3)]
meta = {'gpu': os.environ['GPU_INDEX'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'weight_layers': [9, 13, 19], 'seed': 20261212, 'rotating_weight_bytes': sum((w.numel() * w.element_size() for w in weights)), 'tuning_sha256': hashlib.sha256(_artifacts.read_bytes(table_path)).hexdigest(), 'timing': 'CUDA graph, rotating 3 layers, 5 alternating pairs of 15 repetitions', 'activation': 'FP32 SiLU/multiply as observed compiled service; no BF16 SiLU temporary', 'accuracy_gate': 'NRMSE vs FP32 GEMM rounded BF16 then compiled activation <= 0.0035; finite', 'scope': 'development microbenchmark; no end-to-end or task-accuracy claim'}
for source in [Path(__file__), ROOT / 'application/experiments/source_bf16_gemm/fused_swiglu.py']:
    if Path(source).suffix == '.py':
        record_source_hashes(OUT, sources=[source])
    elif Path(source).suffix != '.md':
        _artifacts.write_bytes(OUT / source.name, _artifacts.read_bytes(source))
_artifacts.write_text(OUT / 'environment.json', json.dumps(meta, indent=2))
rows = []
for m in [1, 8, 32, 64, 128, 256, 512]:
    check_gpu_ownership(os.getpid())
    x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
    projection = [torch.empty((m, 37888), device=x.device, dtype=x.dtype) for _ in weights]
    outputs = [torch.empty((m, 18944), device=x.device, dtype=x.dtype) for _ in weights]
    reference = F.linear(x.float(), weights[0].float()).bfloat16()
    reference_out = torch.empty_like(outputs[0])
    compiled_activation(reference_out, reference)
    baseline_out = F.linear(x, weights[0])
    compiled_activation(outputs[0], baseline_out)
    denom = reference_out.float().square().mean()
    base_error = float(((outputs[0].float() - reference_out.float()).square().mean() / denom).sqrt())

    def original():
        for w, p, y in zip(weights, projection, outputs):
            torch.mm(x, w.t(), out=p)
            compiled_activation(y, p)
    algo = table['entries'].get(f'{m},37888,3584')

    def tuned():
        for w, p, y in zip(weights, projection, outputs):
            if algo is None:
                torch.mm(x, w.t(), out=p)
            else:
                lt.run(x, w, algo, out=p)
            compiled_activation(y, p)
    options = []
    for config in configs:
        check_gpu_ownership(os.getpid())
        try:
            y = fused(x, weights[0], config)
            error = float(((y.float() - reference_out.float()).square().mean() / denom).sqrt())
            good = bool(torch.isfinite(y).all()) and error <= 0.0035

            def candidate():
                for w, out in zip(weights, outputs):
                    fused(x, w, config, out)
            result = timed(candidate, repeats=9)
            from application.experiments.source_bf16_gemm.fused_swiglu import kernel
            bm, bn, bk, nw, ns = config
            compiled = kernel[1, 1](x, weights[0], outputs[0], m, 18944, 3584, bm, bn, bk, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
            options.append({'config': config, 'nrmse': error, 'finite': bool(torch.isfinite(y).all()), 'passes_numeric_gate': good, 'median_ms': result['median_ms'] / 3, 'registers_per_thread': compiled.n_regs, 'shared_bytes': compiled.metadata.shared})
        except Exception as exc:
            options.append({'config': config, 'error': repr(exc), 'passes_numeric_gate': False})
    valid = [r for r in options if r['passes_numeric_gate']]
    if not valid:
        raise RuntimeError(f'No numerically valid configuration at M={m}: {options}')
    best = min(valid, key=lambda r: r['median_ms'])
    config = best['config']

    def selected():
        for w, out in zip(weights, outputs):
            fused(x, w, config, out)
    timings = {'original': [], 'lt_separate': [], 'fused': []}
    for rep in range(5):
        check_gpu_ownership(os.getpid())
        order = [('original', original), ('lt_separate', tuned), ('fused', selected)]
        if rep % 2:
            order.reverse()
        for name, fn in order:
            timings[name].append(timed(fn, repeats=15)['median_ms'] / 3)
    row = {'m': m, 'baseline_nrmse': base_error, 'configs': options, 'selected': best, 'paired_ms': timings, 'lt_shape_hit': algo is not None, 'speedup_vs_original': statistics.median([a / b for a, b in zip(timings['original'], timings['fused'])]), 'speedup_vs_lt_separate': statistics.median([a / b for a, b in zip(timings['lt_separate'], timings['fused'])])}
    rows.append(row)
    _artifacts.write_text(OUT / 'measurements.json', json.dumps({'environment': meta, 'rows': rows}, indent=2))
    print('M', m, 'fusion speedup vs original', round(row['speedup_vs_original'], 3), 'vs Lt', round(row['speedup_vs_lt_separate'], 3), 'numeric', best['nrmse'], flush=True)
_artifacts.write_text(OUT / 'status.json', json.dumps({'status': 'completed', 'shapes': len(rows), 'service_enabled': False}, indent=2))
print('Finished', OUT, flush=True)
