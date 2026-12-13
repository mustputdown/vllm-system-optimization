"""Expose already-supported CUTLASS channel scales at BF16->FP8 weight conversion."""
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
p = Path(importlib.metadata.distribution('vllm').locate_file('vllm/model_executor/layers/quantization/fp8.py'))
a = _artifacts.read_text(p)
old = '            qweight, weight_scale = ops.scaled_fp8_quant(layer.weight,\n                                                         scale=None)\n'
new = '            # CUTLASS supports per-output-channel weight scales. Preserve\n            # the original path for Marlin and backends lacking this support.\n            channelwise = (not self.use_marlin\n                           and self.fp8_linear.cutlass_fp8_supported)\n            qweight, weight_scale = ops.scaled_fp8_quant(\n                layer.weight, scale=None,\n                use_per_token_if_dynamic=channelwise)\n'
assert a.count(old) == 1
b = a.replace(old, new)
_artifacts.write_text(HERE / 'overlay/baseline_fp8.py', a)
_artifacts.write_text(HERE / 'overlay/fp8.py', b)
_artifacts.write_text(HERE / 'fp8.patch', ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile='vllm/model_executor/layers/quantization/fp8.py', tofile='vllm/model_executor/layers/quantization/fp8.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'vllm': '0.10.1', 'source': str(p), 'baseline_sha256': hashlib.sha256(a.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(b.encode()).hexdigest()}, indent=2))
print('Built FP8 per-channel source patch')
