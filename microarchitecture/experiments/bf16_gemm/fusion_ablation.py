"""Separate fusion benefit from changing the matrix implementation.

Build a separate unfused Triton kernel with the same dot/tile loop, retaining
both BF16 projection outputs, then run the observed compiled activation.
Never rewrites the experimental service kernel.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime, hashlib, importlib.util, json, os, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
import vllm._custom_ops
from safetensors import safe_open
from application.experiments.source_bf16_gemm.fused_swiglu import fused, compiled_activation
from microarchitecture.experiments.decode_profile.calibrate import timed
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/fusion-ablation' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
print(OUT, flush=True)
source = _artifacts.read_text(ROOT / 'application/experiments/source_bf16_gemm/fused_swiglu.py')
start = source.index('    # Do not silently remove')
end = source.index('\n\n\ndef fused', start)
replacement = '    tl.store(Y + rm[:, None] * (2*N) + rn[None, :], gate.to(tl.bfloat16),\n             (rm[:, None] < M) & (rn[None, :] < N))\n    tl.store(Y + rm[:, None] * (2*N) + N + rn[None, :], up.to(tl.bfloat16),\n             (rm[:, None] < M) & (rn[None, :] < N))\n'
separate = source[:start] + replacement + source[end:]
path = OUT / 'unfused_kernel.py'
_artifacts.write_text(path, separate)
spec = importlib.util.spec_from_file_location('fusion_unfused_ablation', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(model / 'model.safetensors.index.json'))['weight_map']
weights = []
for layer in [11, 17, 23]:
    pieces = []
    for kind in ['gate', 'up']:
        name = f'model.layers.{layer}.mlp.{kind}_proj.weight'
        with safe_open(model / index[name], framework='pt', device='cpu') as f:
            pieces.append(f.get_tensor(name).cuda())
    weights.append(torch.cat(pieces))
torch.manual_seed(20261214)
rows = []
for m in [32, 64, 128]:
    x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
    ys = [torch.empty(m, 18944, device=x.device, dtype=x.dtype) for _ in weights]
    ps = [torch.empty(m, 37888, device=x.device, dtype=x.dtype) for _ in weights]
    config = (16, 64, 64, 4, 3) if m < 128 else (32, 64, 64, 4, 3)
    bm, bn, bk, nw, ns = config

    def unfused():
        for w, p, y in zip(weights, ps, ys):
            module.kernel[(m + bm - 1) // bm, (18944 + bn - 1) // bn](x, w, p, m, 18944, 3584, bm, bn, bk, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
            compiled_activation(y, p)

    def candidate():
        for w, y in zip(weights, ys):
            fused(x, w, config, y)
    unfused()
    ref = ys[0].clone()
    native = torch.empty_like(ref)
    torch.ops._C.silu_and_mul(native, ps[0])
    eager = F.silu(ps[0][:, :18944]) * ps[0][:, 18944:]
    native_error = float(((native.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt())
    native_eager_equal = float((native == eager).float().mean())
    candidate()
    equal = torch.equal(ref, ys[0])
    error = float(((ref.float() - ys[0].float()).square().mean() / ref.float().square().mean()).sqrt())
    assert error < 0.0001
    values = {'unfused': [], 'fused': [], 'activation_only': []}
    for rep in range(5):
        check_gpu_ownership(os.getpid())
        order = [('unfused', unfused), ('fused', candidate)]
        if rep % 2:
            order.reverse()
        for name, fn in order:
            values[name].append(timed(fn, repeats=21)['median_ms'] / 3)
        values['activation_only'].append(timed(lambda: [compiled_activation(y, p) for y, p in zip(ys, ps)], repeats=21)['median_ms'] / 3)
    row = {'m': m, 'config': config, 'paired_ms': values, 'same_dot_output_nrmse': error, 'bit_equal': equal, 'native_cuda_activation_nrmse_vs_compiled_same_projection': native_error, 'native_cuda_equal_fraction_vs_eager_bf16_silu_multiply': native_eager_equal, 'fusion_speedup': statistics.median([a / b for a, b in zip(values['unfused'], values['fused'])]), 'intermediate_write_read_bytes_eliminated_per_layer': 4 * m * 37888, 'note': 'Ablation isolates a code transformation, but compiler resource allocation may change; not a DRAM traffic counter.'}
    rows.append(row)
    print(json.dumps(row), flush=True)
    _artifacts.write_text(OUT / 'measurements.json', json.dumps({'source_kernel_sha256': hashlib.sha256(source.encode()).hexdigest(), 'seed': 20261214, 'rows': rows}, indent=2))
_artifacts.write_text(OUT / 'status.json', '{"status":"completed"}\n')
