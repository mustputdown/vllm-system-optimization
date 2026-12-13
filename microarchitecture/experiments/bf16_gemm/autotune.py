"""Freeze native-layout, precision-constrained algorithms before service trials."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime, json, os, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_INDEX']
import torch
import torch.nn.functional as F
from safetensors import safe_open
from system_software.experiments.bf16_cublaslt.lt import Lt
from microarchitecture.experiments.decode_profile.calibrate import timed
HERE = Path(__file__).resolve().parent
OUT = _artifacts.raw_directory(HERE / 'runs/tuning' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
print(OUT, flush=True)
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
idx = json.loads(_artifacts.read_text(MODEL / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(MODEL / idx[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda()

def weight(kind, i):
    p = f'model.layers.{i}.'
    return torch.cat([load(p + f'mlp.{x}_proj.weight') for x in ['gate', 'up']]) if kind == 'up' else load(p + ('mlp.down_proj.weight' if kind == 'down' else 'self_attn.o_proj.weight'))
torch.manual_seed(20261211)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
torch.backends.cuda.preferred_blas_library('cublas')
lt = Lt()
entries = {}
records = []
meta = {'gpu': os.environ['GPU_INDEX'], 'device': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()), 'torch': torch.__version__, 'cublaslt_version': int(lt.lib.cublasLtGetVersion()), 'reduction_mask': 2, 'compute_type': 'FP32', 'weight_dtype': 'BF16', 'output_dtype': 'BF16', 'weight_layers': [3, 5, 7], 'layout': 'native', 'threshold_min_pair_speedup': 1.015, 'threshold_median_speedup': 1.03, 'seed': 20261211}
ms = [1, 2, 4] + list(range(8, 513, 8)) + [768, 1024, 1536, 2048]
for kind in ['up', 'down', 'out']:
    ws = [weight(kind, i) for i in [3, 5, 7]]
    n, k = ws[0].shape
    wf = ws[0].float()
    for m in ms:
        check_gpu_ownership(os.getpid())
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        ref = F.linear(x.float(), wf)
        original = F.linear(x, ws[0]).float()
        base_err = float(((original - ref).square().mean() / ref.square().mean()).sqrt())

        def baseline():
            return [F.linear(x, w) for w in ws]
        options = []
        for algo in lt.candidates(x, ws[0], 16):
            y = lt.run(x, ws[0], algo)
            error = float(((y.float() - ref).square().mean() / ref.square().mean()).sqrt())
            if error > 0.0019 or error > max(base_err * 1.02, 0.00175):
                continue

            def candidate():
                return [lt.run(x, w, algo) for w in ws]
            t = timed(candidate, repeats=7)
            options.append({'algo': algo, 'nrmse_fp32': error, 'screen_ms': t['median_ms'] / 3})
        if not options:
            continue
        chosen = min(options, key=lambda r: r['screen_ms'])
        a = []
        b = []
        for rep in range(5):

            def selected():
                return [lt.run(x, w, chosen['algo']) for w in ws]
            order = [('baseline', baseline), ('selected', selected)] if rep % 2 == 0 else [('selected', selected), ('baseline', baseline)]
            measured = {name: timed(fn, repeats=11)['median_ms'] / 3 for name, fn in order}
            a.append(measured['baseline'])
            b.append(measured['selected'])
        speedups = [aa / bb for aa, bb in zip(a, b)]
        accept = statistics.median(speedups) >= 1.03 and min(speedups) >= 1.015
        row = {'kind': kind, 'm': m, 'n': n, 'k': k, 'baseline_nrmse_fp32': base_err, 'options': options, 'chosen': chosen, 'baseline_ms': a, 'selected_ms': b, 'paired_speedups': speedups, 'accepted': accept}
        records.append(row)
        if accept:
            entries[f'{m},{n},{k}'] = chosen['algo']
        _artifacts.write_text(OUT / 'measurements.json', json.dumps({'environment': meta, 'rows': records}, indent=2))
        print(kind, m, 'speedup', round(statistics.median(speedups), 3), 'min', round(min(speedups), 3), 'accepted', accept, flush=True)
        del ref, original, y, x
    del ws, wf
    torch.cuda.empty_cache()
plan = {'environment': meta, 'entries': entries, 'source_measurements': str(OUT / 'measurements.json'), 'unknown_shape': 'original F.linear fallback'}
_artifacts.write_text(OUT / 'tuning.json', json.dumps(plan, indent=2))
_artifacts.write_text(ROOT / 'data/calibration/bf16_cublaslt/tuning.json', json.dumps(plan, indent=2))
_artifacts.write_text(OUT / 'status.json', json.dumps({'status': 'completed', 'shapes': len(records), 'selected': len(entries)}, indent=2))
print('Finished', OUT, 'selected', len(entries), flush=True)
