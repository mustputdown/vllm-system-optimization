from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import difflib, hashlib, importlib.metadata, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert importlib.metadata.version('vllm') == '0.10.1'
p = Path(importlib.metadata.distribution('vllm').locate_file('vllm/model_executor/layers/linear.py'))
table = HERE.parents[2] / 'data/calibration/bf16_cublaslt/tuning.json'
plan = json.loads(_artifacts.read_text(table))
shapes = sorted(set((tuple(map(int, k.split(',')[1:])) for k in plan['entries'])))
a = _artifacts.read_text(p)
anchor = '        return dispatch_unquantized_gemm()(layer, x, layer.weight, bias)\n'
assert a.count(anchor) == 1
new = '        # Native BF16 weights/output; only the frozen, validated matrix\n        # shapes use the explicit FP32-reduction cuBLASLt algorithm path.\n        if (x.is_cuda and x.dtype == torch.bfloat16 and bias is None\n                and layer.weight.dtype == torch.bfloat16\n                and tuple(layer.weight.shape) in SHAPES):\n            return tuned_linear(x, layer.weight)\n' + anchor
new = new.replace('SHAPES', repr(tuple(shapes)))
b = a.replace('logger = init_logger(__name__)', 'from system_software.experiments.bf16_cublaslt.runtime import tuned_linear\n\nlogger = init_logger(__name__)').replace(anchor, new)
_artifacts.write_text(HERE / 'overlay/linear.py', b)
_artifacts.write_text(HERE / 'overlay/baseline_linear.py', a)
_artifacts.write_text(HERE / 'linear.patch', ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile='vllm/model_executor/layers/linear.py', tofile='vllm/model_executor/layers/linear.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'source': str(p), 'version': '0.10.1', 'tuning_sha256': hashlib.sha256(_artifacts.read_bytes(table)).hexdigest(), 'baseline_sha256': hashlib.sha256(a.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(b.encode()).hexdigest()}, indent=2))
