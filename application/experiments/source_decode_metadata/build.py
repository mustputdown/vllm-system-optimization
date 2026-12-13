"""Specialize the source path for batches scheduling exactly one token per row."""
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
source = Path(importlib.metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu_model_runner.py'))
old = _artifacts.read_text(source)
start = old.index('        # Get request indices.\n', old.index('    def _prepare_inputs('))
end = old.index('        # Calculate M-RoPE positions.\n', start)
new = '        # A single-token batch has identity row indices, cumsum 1..N,\n        # and zero intra-row offsets. Keep mixed/multi-token batches unchanged.\n        if (max_num_scheduled_tokens == 1\n                and total_num_scheduled_tokens == num_reqs):\n            req_indices = self.arange_np[:num_reqs]\n            cu_num_tokens = self.arange_np[1:num_reqs + 1]\n            positions_np = self.positions_np[:total_num_scheduled_tokens]\n            positions_np[:] = self.input_batch.num_computed_tokens_cpu[:num_reqs]\n        else:\n' + ''.join(('    ' + line if line.strip() else line for line in old[start:end].splitlines(True)))
patched = old[:start] + new + old[end:]
_artifacts.write_text(HERE / 'overlay/gpu_model_runner.py', patched)
_artifacts.write_text(HERE / 'overlay/baseline_gpu_model_runner.py', old)
_artifacts.write_text(HERE / 'metadata.patch', ''.join(difflib.unified_diff(old.splitlines(True), patched.splitlines(True), fromfile='vllm/v1/worker/gpu_model_runner.py', tofile='vllm/v1/worker/gpu_model_runner.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'version': '0.10.1', 'source': str(source), 'baseline_sha256': hashlib.sha256(old.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(patched.encode()).hexdigest()}, indent=2))
print('Built process-local source patch')
