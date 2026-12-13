"""Held-out weights/scales, fallback, torch.compile and CUDA graph checks."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime, hashlib, json, os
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
from application.experiments.source_bf16_fusion_dynamic.runtime import fused_projection
from application.experiments.source_bf16_gemm.fused_swiglu import compiled_activation
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/validation' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
os.environ['TRITON_CACHE_DIR'] = str(OUT / 'triton-cache')
print(OUT, flush=True)
torch.manual_seed(20261213)
torch.backends.cuda.matmul.allow_tf32 = False
model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(model / 'model.safetensors.index.json'))['weight_map']
rows = []
for layer in [11, 17, 23]:
    pieces = []
    for name in ['gate', 'up']:
        key = f'model.layers.{layer}.mlp.{name}_proj.weight'
        with safe_open(model / index[key], framework='pt', device='cpu') as f:
            pieces.append(f.get_tensor(key).cuda())
    w = torch.cat(pieces)
    wf = w.float()
    for m in [32, 64]:
        for scale in [0.1, 1.0, 3.0]:
            check_gpu_ownership(os.getpid())
            x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16) * scale
            p = F.linear(x.float(), wf).bfloat16()
            ref = torch.empty(m, 18944, device='cuda', dtype=x.dtype)
            compiled_activation(ref, p)
            got = fused_projection(x, w)
            error = float(((got.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt())
            assert bool(torch.isfinite(got).all()) and error < 0.001, (layer, m, scale, error)
            rows.append({'layer': layer, 'm': m, 'scale': scale, 'nrmse_vs_fp32_rounded_bf16': error, 'equal_fraction': float((got == ref).float().mean())})
    for m in [13, 128, 517, 769, 2048]:
        x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
        p = F.linear(x, w)
        ref = torch.empty(m, 18944, device='cuda', dtype=x.dtype)
        compiled_activation(ref, p)
        assert torch.equal(ref, fused_projection(x, w))
    x = torch.randn(32, 3584, device='cuda', dtype=torch.bfloat16)
    expected = fused_projection(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_projection(x, w)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(expected, captured)
    if layer == 11:
        compiled = torch.compile(fused_projection, fullgraph=True)
        assert torch.equal(expected, compiled(x, w))
result = {'status': 'completed', 'gpu': os.environ['GPU_INDEX'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'seed': 20261213, 'rows': rows, 'fallback_equal': True, 'cuda_graph_equal': True, 'torch_compile_equal': True, 'kernel_sha256': hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/source_bf16_gemm/fused_swiglu.py')).hexdigest(), 'scope': 'Held-out local numerical check; task accuracy still requires full service evaluation'}
variants = [p for p in _artifacts.glob_files(OUT / 'triton-cache', '*/activation_kernel.json') if 'dynamic_activation.py' in _artifacts.read_text(p.with_suffix('.ttir'))]
result['dynamic_activation_variant_count'] = len(variants)
assert len(variants) == 1, variants
result['dynamic_activation_sha256'] = hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/source_bf16_fusion/dynamic_activation.py')).hexdigest()
_artifacts.write_text(OUT / 'results.json', json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
