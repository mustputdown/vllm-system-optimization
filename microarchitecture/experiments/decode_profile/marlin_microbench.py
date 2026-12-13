"""Explain W8A16's shape sensitivity with actual packed Marlin calls."""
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
pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
if any((x.strip().isdigit() for x in pids.splitlines())):
    raise SystemExit('GPU occupied')
os.environ['CUDA_VISIBLE_DEVICES'] = gpu
import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_fp8_layer_for_marlin, apply_fp8_marlin_linear
spec = importlib.util.spec_from_file_location('timing', Path(__file__).with_name('calibrate.py'))
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)
torch.manual_seed(20261209)
rows = []
for name, k, n in [('mlp_up', 3584, 37888), ('mlp_down', 18944, 3584)]:
    for batch in [int(x) for x in os.environ.get('MATRIX_BATCHES', '1,32,128').split(',')]:
        x = torch.randn(batch, k, device='cuda', dtype=torch.bfloat16)
        weights = [torch.randn(n, k, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
        layers = []
        for w in weights:
            q, s = ops.scaled_fp8_quant(w)
            layer = torch.nn.Module()
            layer.input_size_per_partition = k
            layer.output_size_per_partition = n
            layer.orig_dtype = torch.bfloat16
            layer.weight = torch.nn.Parameter(q.t(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
            prepare_fp8_layer_for_marlin(layer)
            layers.append(layer)

        def marlin(layer):
            return apply_fp8_marlin_linear(x, layer.weight, layer.weight_scale, layer.workspace, n, k, None)
        reference = F.linear(x, weights[0])
        candidate = marlin(layers[0])
        nrms = ((candidate.float() - reference.float()).square().mean() / reference.float().square().mean()).sqrt().item()
        for mode, fn in [('bf16', lambda: [F.linear(x, w) for w in weights]), ('w8a16_marlin', lambda: [marlin(l) for l in layers])]:
            t = timing.timed(fn)
            for key in ('median_ms', 'min_ms', 'max_ms'):
                t[key] /= 3
            rows.append({'layer': name, 'batch': batch, 'k': k, 'n': n, 'mode': mode, **t, 'weight_only_nrmse': nrms, 'working_set': 'rotating_3_weights'})
        del x, weights, layers, reference, candidate, q, s, layer
        torch.cuda.empty_cache()
out = Path(sys.argv[1])
_artifacts.mkdir(out.parent, parents=True, exist_ok=True)
_artifacts.write_text(out, json.dumps({'gpu_index': gpu, 'gpu': torch.cuda.get_device_name(), 'rows': rows, 'note': 'Weights packed offline; BF16 activations, three weight slots, approximation error not model accuracy'}, indent=2))
for row in rows:
    print(row)
