"""Unseen weight layer and custom-op/capture correctness, without retuning."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from safetensors import safe_open
from system_software.experiments.bf16_cublaslt.runtime import Runtime, tuned_linear
from microarchitecture.experiments.decode_profile.calibrate import timed
HERE = Path(__file__).resolve().parent
OUT = _artifacts.raw_directory(HERE / 'runs/validation' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
idx = json.loads(_artifacts.read_text(MODEL / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(MODEL / idx[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda()

def weight(kind, i):
    p = f'model.layers.{i}.'
    return torch.cat([load(p + f'mlp.{a}_proj.weight') for a in ['gate', 'up']]) if kind == 'up' else load(p + 'self_attn.o_proj.weight')
rt = Runtime()
torch.manual_seed(20261212)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.preferred_blas_library('cublas')
rows = []
for kind, shape in [('up', (37888, 3584)), ('out', (3584, 3584))]:
    ws = [weight(kind, i) for i in [9, 11, 13, 17, 19, 23]]
    n, k = shape
    wf = ws[0].float()
    for key in rt.entries:
        m, nn, kk = map(int, key.split(','))
        if (nn, kk) != shape:
            continue
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        ref = F.linear(x.float(), wf)
        actual = tuned_linear(x, ws[0])
        err = float(((actual.float() - ref).square().mean() / ref.square().mean()).sqrt())
        assert err < 0.0019, (key, err)
        a = []
        b = []
        for rep in range(3):
            order = [('baseline', lambda: [F.linear(x, w) for w in ws]), ('tuned', lambda: [tuned_linear(x, w) for w in ws])]
            if rep % 2:
                order.reverse()
            measured = {label: timed(fn, repeats=11)['median_ms'] / len(ws) for label, fn in order}
            a.append(measured['baseline'])
            b.append(measured['tuned'])
        rows.append({'key': key, 'nrmse_fp32': err, 'baseline_ms': a, 'tuned_ms': b, 'paired_speedups': [aa / bb for aa, bb in zip(a, b)]})
        check_gpu_ownership(os.getpid())
    x = torch.randn(13, k, dtype=torch.bfloat16, device='cuda')
    assert torch.equal(tuned_linear(x, ws[0]), F.linear(x, ws[0]))
    x_nc = torch.randn(32, k * 2, dtype=torch.bfloat16, device='cuda')[:, ::2]
    assert torch.equal(tuned_linear(x_nc, ws[0]), F.linear(x_nc, ws[0]))
    del ws, wf, x, ref, actual, x_nc
    torch.cuda.empty_cache()
key = next((k for k in rt.entries if k.endswith(',37888,3584')))
m, n, k = map(int, key.split(','))
w = weight('up', 21)
x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
fn = torch.compile(tuned_linear, fullgraph=True, dynamic=True)
expected = tuned_linear(x, w)
for _ in range(3):
    actual = fn(x, w)
assert torch.equal(actual, expected)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    captured = tuned_linear(x, w)
graph.replay()
torch.cuda.synchronize()
assert torch.equal(captured, expected)
result = {'gpu': os.environ['GPU_INDEX'], 'holdout_weight_layers': [9, 11, 13, 17, 19, 23], 'rows': rows, 'fallbacks_equal': True, 'compiled_equal': True, 'cuda_graph_equal': True, 'retuned': False}
_artifacts.write_text(OUT / 'results.json', json.dumps(result, indent=2))
_artifacts.write_text(OUT / 'status.json', json.dumps({'status': 'completed', 'cases': len(rows)}, indent=2))
print('Finished', OUT, flush=True)
