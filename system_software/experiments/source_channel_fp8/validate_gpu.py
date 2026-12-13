"""Use actual Qwen down-projection weights and real CUTLASS FP8 kernels."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime
import json
import os
from pathlib import Path
import statistics
import sys
import time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from safetensors import safe_open
from torch.profiler import profile, ProfilerActivity
HERE = Path(__file__).resolve().parent
OUT = _artifacts.raw_directory(HERE / 'runs/gpu-validation' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
index = json.loads(_artifacts.read_text(model / 'model.safetensors.index.json'))
weights = []
names = []
for layer in [0, 1, 2]:
    name = f'model.layers.{layer}.mlp.down_proj.weight'
    names.append(name)
    with safe_open(model / index['weight_map'][name], framework='pt', device='cpu') as f:
        weights.append(f.get_tensor(name).cuda())
q_tensor = [ops.scaled_fp8_quant(w) for w in weights]
q_channel = [ops.scaled_fp8_quant(w, use_per_token_if_dynamic=True) for w in weights]
errors = []
for name, w, (qt, st), (qc, sc) in zip(names, weights, q_tensor, q_channel):
    assert sc.shape == (w.shape[0], 1)
    for label, q, s in [('tensor', qt, st), ('channel', qc, sc)]:
        deq = q.float() * s
        nrms = ((deq - w.float()).square().mean() / w.float().square().mean()).sqrt().item()
        errors.append({'weight': name, 'mode': label, 'weight_nrmse': nrms, 'scale_shape': list(s.shape)})
rows = []
torch.manual_seed(20261210)
for m in [1, 32, 128, 512]:
    x = torch.randn(m, weights[0].shape[1], device='cuda', dtype=torch.bfloat16)
    qx, sx = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    for label, quantized in [('tensor', q_tensor), ('channel', q_channel)]:
        errors_out = []
        for w, (q, s) in zip(weights, quantized):
            candidate = ops.cutlass_scaled_mm(qx, q.t(), sx, s, torch.bfloat16)
            ref = F.linear(x, w)
            errors_out.append(((candidate.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt().item())
        samples = []
        for _ in range(7):
            start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(3):
                for q, s in quantized:
                    ops.cutlass_scaled_mm(qx, q.t(), sx, s, torch.bfloat16)
            start.record()
            for _ in range(10):
                for q, s in quantized:
                    qa, sa = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    ops.cutlass_scaled_mm(qa, q.t(), sa, s, torch.bfloat16)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 30)
        rows.append({'m': m, 'mode': label, 'median_ms_per_layer': statistics.median(samples), 'raw_ms': samples, 'output_nrmse_by_weight': errors_out, 'dynamic_activation_quant_timed': True, 'weights_rotated': 3})
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for q, s in q_channel:
        qa, sa = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        ops.cutlass_scaled_mm(qa, q.t(), sa, s, torch.bfloat16)
    torch.cuda.synchronize()
prof.export_chrome_trace(str(OUT / 'channel.trace.json'))
check_gpu_ownership(os.getpid())
result = {'gpu': os.environ['GPU_INDEX'], 'weights': names, 'weight_errors': errors, 'rows': rows, 'note': 'Real weights/random activations, not task quality. Three weights rotate to exceed L2 working set; no hardware counters.'}
_artifacts.write_text(OUT / 'results.json', json.dumps(result, indent=2))
print(OUT, flush=True)
