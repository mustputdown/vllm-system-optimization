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
from system_software.experiments.bf16_cublaslt.lt import Lt
from microarchitecture.experiments.decode_profile.calibrate import timed
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
idx = json.loads(_artifacts.read_text(MODEL / 'model.safetensors.index.json'))['weight_map']

def load(name):
    with safe_open(MODEL / idx[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda()
OUT = _artifacts.raw_directory(Path(__file__).resolve().parent / 'runs/lt-probes' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.preferred_blas_library('cublas')
torch.manual_seed(20261211)
lt = Lt()
rows = []
for kind in ['up', 'down', 'out']:
    p = 'model.layers.6.'
    w = torch.cat([load(p + f'mlp.{x}_proj.weight') for x in ['gate', 'up']]) if kind == 'up' else load(p + ('mlp.down_proj.weight' if kind == 'down' else 'self_attn.o_proj.weight'))
    wc = w.t().contiguous().t()
    for m in [32, 64, 128, 512, 2048]:
        x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device='cuda')
        ref = F.linear(x.float(), w.float())
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        base = timed(lambda: F.linear(x, w), repeats=11)
        original = F.linear(x, w).float()
        baseline_error = float(((original - ref).square().mean() / ref.square().mean()).sqrt())
        options = []
        for layout, weight in [('native', w), ('transposed', wc)]:
            for algo in lt.candidates(x, weight, 16):
                y = lt.run(x, weight, algo)
                error = float(((y.float() - ref).square().mean() / ref.square().mean()).sqrt())
                assert error < 0.0019, (kind, m, algo, error)
                t = timed(lambda: lt.run(x, weight, algo), repeats=11)
                options.append({'layout': layout, 'algo': algo, 'nrmse_fp32': error, **t})
        best = min(options, key=lambda z: z['median_ms'])
        rows.append({'kind': kind, 'm': m, 'baseline': base, 'baseline_nrmse_fp32': baseline_error, 'options': options})
        _artifacts.write_text(OUT / 'measurements.json', json.dumps({'gpu': os.environ['GPU_INDEX'], 'cublaslt_version': int(lt.lib.cublasLtGetVersion()), 'rows': rows}, indent=2))
        print(kind, m, 'baseline', round(base['median_ms'], 4), 'best', best['layout'], round(best['median_ms'], 4), 'speedup', round(base['median_ms'] / best['median_ms'], 3), 'errors', baseline_error, best['nrmse_fp32'], flush=True)
        check_gpu_ownership(os.getpid())
    del w, wc, x, ref, original, y
    torch.cuda.empty_cache()
print('Finished', OUT, flush=True)
