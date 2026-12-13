"""Compare real vLLM FP8 CUTLASS linear calls against BF16 at identical shapes."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
gpu = os.environ.get('GPU_INDEX', '2')
busy = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
if any((x.strip().isdigit() for x in busy.splitlines())):
    raise SystemExit('GPU occupied')
os.environ['CUDA_VISIBLE_DEVICES'] = gpu
import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
spec = importlib.util.spec_from_file_location('calibration_helpers', Path(__file__).with_name('calibrate.py'))
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
torch.manual_seed(20261209)
rows = []
for label, k, n in [('mlp_up', 3584, 37888), ('mlp_down', 18944, 3584)]:
    for batch in (1, 32, 128):
        x = torch.randn(batch, k, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
        qw, sw = ops.scaled_fp8_quant(w)

        def fp8():
            qx, sx = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            return ops.cutlass_scaled_mm(qx, qw.t(), sx, sw, torch.bfloat16)
        reference = F.linear(x, w)
        candidate = fp8()
        nrms = ((candidate.float() - reference.float()).square().mean() / reference.float().square().mean()).sqrt().item()
        for mode, fn in [('bf16', lambda: F.linear(x, w)), ('fp8_dynamic', fp8)]:
            timed = helpers.timed(fn)
            rows.append({'layer': label, 'batch': batch, 'k': k, 'n': n, 'mode': mode, **timed, 'fp8_nrmse': nrms, 'weight_bytes': w.numel() * (2 if mode == 'bf16' else 1), 'activation_quantization_timed': mode == 'fp8_dynamic'})
        del x, w, qw, sw, reference, candidate
        torch.cuda.empty_cache()
for label, k, n in [('mlp_up', 3584, 37888), ('mlp_down', 18944, 3584)]:
    for batch in (1, 32, 128):
        x = torch.randn(batch, k, device='cuda', dtype=torch.bfloat16)
        weights = [torch.randn(n, k, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
        quantized = [ops.scaled_fp8_quant(w) for w in weights]

        def bf16_cycle():
            return [F.linear(x, w) for w in weights]

        def fp8_cycle():
            result = []
            for qw, sw in quantized:
                qx, sx = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                result.append(ops.cutlass_scaled_mm(qx, qw.t(), sx, sw, torch.bfloat16))
            return result
        for mode, fn in [('bf16', bf16_cycle), ('fp8_dynamic', fp8_cycle)]:
            timed = helpers.timed(fn)
            for metric in ('median_ms', 'min_ms', 'max_ms'):
                timed[metric] /= 3
            rows.append({'layer': label, 'batch': batch, 'k': k, 'n': n, 'mode': mode, **timed, 'weight_bytes': weights[0].numel() * (2 if mode == 'bf16' else 1), 'weight_working_set_bytes': 3 * weights[0].numel() * (2 if mode == 'bf16' else 1), 'working_set': 'rotating_3_weights', 'activation_quantization_timed': mode == 'fp8_dynamic'})
        del x, weights, quantized
        torch.cuda.empty_cache()
record = {'gpu_index': gpu, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'seed': 20261209, 'note': 'Weights quantized once; dynamic activation quantization included; random-tensor NRMSE is not model accuracy; no hardware counters', 'rows': rows}
out = Path(sys.argv[1])
_artifacts.mkdir(out.parent, parents=True, exist_ok=True)
_artifacts.write_text(out, json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
