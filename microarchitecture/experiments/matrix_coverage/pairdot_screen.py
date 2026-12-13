"""Real-weight development screen at shapes motivated by the full census."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime, hashlib, json, os, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from safetensors import safe_open
from application.experiments.source_bf16_pairdot.kernel import run
from application.experiments.source_bf16_fusion.dynamic_activation import compiled_activation
from microarchitecture.experiments.decode_profile.calibrate import timed
from system_software.experiments.bf16_cublaslt.lt import Lt
HERE = Path(__file__).resolve().parent
OUT = _artifacts.raw_directory(HERE / 'runs/pairdot' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
print(OUT, flush=True)
os.environ['TRITON_CACHE_DIR'] = str(OUT / 'triton-cache')
model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(model / 'model.safetensors.index.json'))['weight_map']
weights = []
for layer in [9, 13, 19]:
    parts = []
    for kind in ['gate', 'up']:
        name = f'model.layers.{layer}.mlp.{kind}_proj.weight'
        with safe_open(model / index[name], framework='pt', device='cpu') as f:
            parts.append(f.get_tensor(name).cuda())
    weights.append(torch.cat(parts))
torch.manual_seed(20261214)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.preferred_blas_library('cublas')
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
lt = Lt()
table = json.loads(_artifacts.read_text(ROOT / 'data/calibration/bf16_cublaslt/tuning.json'))['entries']
configs = [(*v, layout) for v in [(16, 128, 32, 4, 3), (16, 128, 64, 4, 3), (32, 128, 32, 4, 3), (32, 128, 64, 4, 3), (64, 128, 32, 4, 3), (64, 128, 64, 8, 3), (32, 256, 32, 8, 3), (32, 256, 64, 8, 3), (64, 256, 32, 8, 3), (64, 256, 64, 8, 3), (32, 128, 64, 4, 4), (64, 128, 64, 4, 3)] for layout in [0, 1]]
meta = {'gpu': os.environ['GPU_INDEX'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'layers': [9, 13, 19], 'seed': 20261214, 'weight_layout': 'original native, no weight permutation', 'M': 'runtime non-specialized', 'precision': 'BF16 operands, FP32 accumulation, BF16 projection rounding then FP32 activation', 'paired_measurements': 5, 'weights_bytes': sum((w.numel() * 2 for w in weights)), 'diagnostic_development_only': True, 'kernel_sha256': hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/source_bf16_pairdot/kernel.py')).hexdigest()}
record_source_hashes(OUT, sources=[ROOT / 'application/experiments/source_bf16_pairdot/kernel.py'])
record_source_hashes(OUT, sources=[Path(__file__)])
rows = []
for m in [32, 64, 120, 128, 136, 160, 168, 184, 192, 200, 256, 512, 768, 1024, 1536, 2048]:
    check_gpu_ownership(os.getpid())
    x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
    ps = [torch.empty(m, 37888, device='cuda', dtype=x.dtype) for w in weights]
    ys = [torch.empty(m, 18944, device='cuda', dtype=x.dtype) for w in weights]
    reference = F.linear(x.float(), weights[0].float()).bfloat16()
    ref = torch.empty_like(ys[0])
    compiled_activation(ref, reference)
    denom = ref.float().square().mean()

    def original():
        for w, p, y in zip(weights, ps, ys):
            torch.mm(x, w.t(), out=p)
            compiled_activation(y, p)
    algo = table.get(f'{m},37888,3584')

    def prior():
        for w, p, y in zip(weights, ps, ys):
            if algo is None:
                torch.mm(x, w.t(), out=p)
            else:
                lt.run(x, w, algo, out=p)
            compiled_activation(y, p)
    options = []
    for config in configs:
        try:
            out, compiled = run(x, weights[0], config)
            err = float(((out.float() - ref.float()).square().mean() / denom).sqrt())
            valid = bool(torch.isfinite(out).all()) and err < 0.001
            if not valid:
                options.append({'config': config, 'nrmse': err, 'valid': False})
                continue

            def candidate():
                for w, y in zip(weights, ys):
                    run(x, w, config, y)
            t = timed(candidate, repeats=9)['median_ms'] / 3
            options.append({'config': config, 'nrmse': err, 'valid': True, 'median_ms': t, 'registers': compiled.n_regs, 'shared_bytes': compiled.metadata.shared, 'spills': compiled.n_spills})
        except Exception as exc:
            options.append({'config': config, 'valid': False, 'error': repr(exc)})
    good = [v for v in options if v['valid']]
    if not good:
        raise RuntimeError(f'No valid kernel at M={m}: {options}')
    selected = min(good, key=lambda r: r['median_ms'])
    config = selected['config']

    def chosen():
        for w, y in zip(weights, ys):
            run(x, w, config, y)
    times = {'original': [], 'lt': [], 'pairdot': []}
    for rep in range(5):
        check_gpu_ownership(os.getpid())
        order = [('original', original), ('lt', prior), ('pairdot', chosen)]
        if rep % 2:
            order.reverse()
        for name, fn in order:
            times[name].append(timed(fn, repeats=15)['median_ms'] / 3)
    row = {'m': m, 'options': options, 'selected': selected, 'paired_ms': times, 'speedup_vs_original': statistics.median([a / b for a, b in zip(times['original'], times['pairdot'])]), 'speedup_vs_lt': statistics.median([a / b for a, b in zip(times['lt'], times['pairdot'])]), 'lt_hit': algo is not None}
    rows.append(row)
    _artifacts.write_text(OUT / 'measurements.json', json.dumps({'environment': meta, 'rows': rows}, indent=2))
    print('M', m, 'vs original', round(row['speedup_vs_original'], 3), 'vs Lt', round(row['speedup_vs_lt'], 3), 'config', config, flush=True)
_artifacts.write_text(OUT / 'status.json', json.dumps({'status': 'completed', 'shapes': len(rows), 'service_enabled': False}, indent=2))
print('Finished', OUT, flush=True)
