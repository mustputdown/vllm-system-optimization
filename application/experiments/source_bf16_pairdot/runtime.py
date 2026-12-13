"""Frozen nearest-shape kernel dispatch, with all configurations warmed offline."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json, os
from pathlib import Path
import torch
import torch.nn.functional as F
from vllm.utils import direct_register_custom_op
from application.experiments.source_bf16_pairdot.kernel import run
from application.experiments.source_bf16_fusion.dynamic_activation import compiled_activation

class Runtime:

    def __init__(self, w):
        path = Path(os.environ.get('VLLM_PAIRDOT_TABLE', str(Path(__file__).resolve().parents[1] / 'data/pairdot/routing.json')))
        self.plan = json.loads(_artifacts.read_text(path))
        meta = self.plan['environment']
        if meta['torch'] != torch.__version__ or meta['device'] != torch.cuda.get_device_name(w.device):
            raise RuntimeError('Pairdot routing belongs to another Torch/GPU environment')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Pairdot must warm before CUDA graph capture')
        self.points = {int(m): tuple(v) for m, v in self.plan['points'].items()}
        self.device = w.device
        x = torch.zeros((32, 3584), device=w.device, dtype=w.dtype)
        for config in sorted(set(self.points.values())):
            run(x, w, config)
        y = x.new_empty((32, 18944))
        compiled_activation(y, F.linear(x, w))
        torch.cuda.synchronize()
        print('PAIRDOT_FROZEN points=' + str(len(self.points)) + ' configs=' + str(len(set(self.points.values()))), flush=True)

    def call(self, x, w):
        flat = x.reshape(-1, x.shape[-1])
        m = flat.shape[0]
        if x.device == self.device == w.device and tuple(w.shape) == (37888, 3584) and flat.is_contiguous() and w.is_contiguous() and (32 <= m <= 2048):
            anchor = min(self.points, key=lambda a: (abs(a - m), a))
            y, _ = run(flat, w, self.points[anchor])
        else:
            p = F.linear(flat, w)
            y = flat.new_empty((m, w.shape[0] // 2))
            compiled_activation(y, p)
        return y.view(*x.shape[:-1], w.shape[0] // 2)
_runtime = None

def _impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    global _runtime
    if _runtime is None:
        _runtime = Runtime(w)
    return _runtime.call(x, w)

def _fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w.shape[0] // 2))
direct_register_custom_op('project_pairdot_swiglu', _impl, [], _fake)

def fused_projection(x, w):
    return torch.ops.vllm.project_pairdot_swiglu(x, w)
