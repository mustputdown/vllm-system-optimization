"""Generate an import overlay, leaving installed vLLM untouched."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import difflib
import hashlib
import importlib.metadata
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert importlib.metadata.version('vllm') == '0.10.1'
source = Path(importlib.metadata.distribution('vllm').locate_file('vllm/model_executor/models/qwen2.py'))
a = _artifacts.read_text(source)
anchor = '    def forward(self, x):\n        gate_up, _ = self.gate_up_proj(x)\n        x = self.act_fn(gate_up)\n        x, _ = self.down_proj(x)\n        return x\n'
assert a.count(anchor) == 1
replacement = '    def forward(self, x):\n        weight = self.gate_up_proj.weight\n        if (x.is_cuda and x.dtype == torch.bfloat16\n                and weight.dtype == torch.bfloat16\n                and tuple(weight.shape) == (37888, 3584)\n                and self.gate_up_proj.quant_method.__class__.__name__ == "UnquantizedLinearMethod"):\n            x = fused_projection(x, weight)\n        else:\n            gate_up, _ = self.gate_up_proj(x)\n            x = self.act_fn(gate_up)\n        x, _ = self.down_proj(x)\n        return x\n'
b = a.replace(anchor, replacement)
marker = 'class Qwen2MLP(nn.Module):'
b = b.replace(marker, 'from application.experiments.source_bf16_pairdot.runtime import fused_projection\n\n\n' + marker)
overlay = HERE / 'overlay'
_artifacts.mkdir(overlay, exist_ok=True)
_artifacts.write_text(overlay / 'qwen2.py', b)
_artifacts.write_text(overlay / 'baseline_qwen2.py', a)
_artifacts.write_text(HERE / 'qwen2.patch', ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile='vllm/model_executor/models/qwen2.py', tofile='vllm/model_executor/models/qwen2.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'source': str(source), 'version': '0.10.1', 'baseline_sha256': hashlib.sha256(a.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(b.encode()).hexdigest(), 'supported': 'single-GPU Qwen2.5-7B BF16 unquantized, no adapters; experimental default off', 'fused_m_range': [32, 2048], 'routing_sha256': hashlib.sha256(_artifacts.read_bytes(HERE.parents[1] / 'data/pairdot/routing.json')).hexdigest()}, indent=2))
