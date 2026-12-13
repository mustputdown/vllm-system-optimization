"""Frozen shape dispatch. No online tuning, quantization, or global BLAS flags."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import hashlib
import json
import os
import threading
from pathlib import Path
import torch
import torch.nn.functional as F
from vllm.utils import direct_register_custom_op
from system_software.experiments.bf16_cublaslt.lt import Lt

class Runtime:

    def __init__(self):
        path = Path(os.environ.get('VLLM_BF16_GEMM_TABLE', str(Path(__file__).resolve().parents[3] / 'data/calibration/bf16_cublaslt/tuning.json')))
        raw = _artifacts.read_bytes(path)
        plan = json.loads(raw)
        meta = plan['environment']
        self.device = torch.cuda.current_device()
        self.lock = threading.RLock()
        self.entries = plan['entries']
        self.lt = Lt(max((v['workspace_bytes'] for v in self.entries.values()), default=0))
        if meta['torch'] != torch.__version__ or meta['cublaslt_version'] != int(self.lt.lib.cublasLtGetVersion()) or meta['capability'] != list(torch.cuda.get_device_capability()) or (meta['device'] != torch.cuda.get_device_name()):
            raise RuntimeError('BF16 algorithm table does not match this Torch/cuBLASLt/GPU; recalibrate')
        assert all((v['reduction'] in (0, 2) for v in self.entries.values()))
        print('BF16_TUNED_GEMM table_sha256=' + hashlib.sha256(raw).hexdigest() + ' entries=' + str(len(self.entries)), flush=True)

    def run(self, x, w):
        if x.device.index != self.device or x.device != w.device:
            return F.linear(x, w)
        if not x.is_contiguous() or not w.is_contiguous() or x.data_ptr() % 256 or w.data_ptr() % 256:
            return F.linear(x, w)
        flat = x.view(-1, x.shape[-1])
        m, k = flat.shape
        n = w.shape[0]
        record = self.entries.get(f'{m},{n},{k}')
        if record is None:
            return F.linear(x, w)
        with self.lock:
            return self.lt.run(flat, w, record).view(*x.shape[:-1], n)
_runtime = None

def _impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime.run(x, w)

def _fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w.shape[0]))
direct_register_custom_op('project_bf16_linear', _impl, [], _fake)

def tuned_linear(x, w):
    return torch.ops.vllm.project_bf16_linear(x, w)
