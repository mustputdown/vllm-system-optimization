"""Frozen dispatch: held-out layers and shapes, graph/compile, numerical checks."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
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
from application.experiments.source_bf16_pairdot.runtime import fused_projection
from application.experiments.source_bf16_fusion.dynamic_activation import compiled_activation
from microarchitecture.experiments.decode_profile.calibrate import timed
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/validation' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
os.environ['TRITON_CACHE_DIR'] = str(OUT / 'triton-cache')
print(OUT, flush=True)
torch.manual_seed(20261215)
torch.backends.cuda.matmul.allow_tf32 = False
model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(model / 'model.safetensors.index.json'))['weight_map']
weights = []
for layer in [11, 17, 23]:
    parts = []
    for kind in ['gate', 'up']:
        name = f'model.layers.{layer}.mlp.{kind}_proj.weight'
        with safe_open(model / index[name], framework='pt', device='cpu') as f:
            parts.append(f.get_tensor(name).cuda())
    weights.append(torch.cat(parts))
ms = [40, 48, 80, 96, 112, 144, 152, 176, 208, 224, 280, 384, 640, 896, 1280, 1792, 1947, 2013]
numeric = []
performance = []
for m in ms:
    check_gpu_ownership(os.getpid())
    for li, w in enumerate(weights):
        for scale in [0.1, 1.0, 3.0]:
            x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16) * scale
            p = F.linear(x.float(), w.float()).bfloat16()
            ref = x.new_empty((m, 18944))
            compiled_activation(ref, p)
            y = fused_projection(x, w)
            err = float(((y.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt())
            assert bool(torch.isfinite(y).all()) and err < 0.001, (m, li, scale, err)
            numeric.append({'m': m, 'layer': [11, 17, 23][li], 'scale': scale, 'nrmse': err})
    x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
    ps = [x.new_empty((m, 37888)) for _ in weights]
    ys = [x.new_empty((m, 18944)) for _ in weights]

    def original():
        for w, p, y in zip(weights, ps, ys):
            torch.mm(x, w.t(), out=p)
            compiled_activation(y, p)

    def candidate():
        for w in weights:
            fused_projection(x, w)
    pairs = []
    for rep in range(5):
        order = [('base', original), ('pairdot', candidate)]
        if rep % 2:
            order.reverse()
        times = {n: timed(fn, repeats=11)['median_ms'] / 3 for n, fn in order}
        pairs.append(times)
    speed = statistics.median((p['base'] / p['pairdot'] for p in pairs))
    performance.append({'m': m, 'pairs': pairs, 'speedup': speed})
    print('M', m, 'heldout speedup', round(speed, 3), flush=True)
for m in [1, 13, 24, 2053]:
    x = torch.randn(m, 3584, device='cuda', dtype=torch.bfloat16)
    w = weights[0]
    ref = x.new_empty((m, 18944))
    compiled_activation(ref, F.linear(x, w))
    assert torch.equal(ref, fused_projection(x, w))
x = torch.randn(137, 3584, device='cuda', dtype=torch.bfloat16)
w = weights[0]
expected = fused_projection(x, w)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    captured = fused_projection(x, w)
graph.replay()
torch.cuda.synchronize()
assert torch.equal(expected, captured)
assert torch.equal(expected, torch.compile(fused_projection, fullgraph=True)(x, w))
result = {'status': 'completed', 'numeric': numeric, 'performance': performance, 'max_nrmse': max((r['nrmse'] for r in numeric)), 'all_heldout_speedups_ge_0_98': all((r['speedup'] >= 0.98 for r in performance)), 'fallback_equal': True, 'cuda_graph_equal': True, 'torch_compile_equal': True, 'routing_sha256': hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/data/pairdot/routing.json')).hexdigest(), 'kernel_sha256': hashlib.sha256(_artifacts.read_bytes(Path(__file__).parent / 'kernel.py')).hexdigest()}
_artifacts.write_text(OUT / 'results.json', json.dumps(result, indent=2))
print('Finished', OUT, 'max error', result['max_nrmse'], 'min speedup', min((r['speedup'] for r in performance)), flush=True)
