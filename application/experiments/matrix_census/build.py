"""Generate local import overlays over pinned vLLM; do not edit installation."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import difflib, hashlib, importlib.metadata, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
overlay = HERE / 'overlay'
_artifacts.mkdir(overlay, exist_ok=True)
assert importlib.metadata.version('vllm') == '0.10.1'
dist = importlib.metadata.distribution('vllm')
records = []
for name in ['gpu_model_runner', 'gpu_worker']:
    p = Path(dist.locate_file(f'vllm/v1/worker/{name}.py'))
    a = _artifacts.read_text(p)
    b = a
    if name == 'gpu_model_runner':
        marker = '        self._update_states(scheduler_output)\n'
        assert b.count(marker) == 1
        b = b.replace(marker, marker + '        _study = study_begin(self, scheduler_output)\n')
        start = b.index('        # Prepare the decoder inputs.\n', b.index('    def execute_model('))
        end = b.index('        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens\n', start)
        chunk = b[start:end]
        b = b[:start] + '        with _study.cpu("prepare"):\n' + ''.join(('    ' + line if line.strip() else line for line in chunk.splitlines(True))) + b[end:]
        marker = '        with set_forward_context(\n                attn_metadata,\n'
        assert b.count(marker) == 1
        b = b.replace(marker, '        with _study.model(num_input_tokens, cudagraph_runtime_mode, max_query_len), set_forward_context(\n                attn_metadata,\n')
        marker = '            logits = self.model.compute_logits(sample_hidden_states, None)\n'
        assert b.count(marker) == 1
        b = b.replace(marker, '            with _study.head(sample_hidden_states.shape[0]):\n    ' + marker)
        marker = '            valid_sampled_token_ids = sampled_token_ids.tolist()\n'
        assert b.count(marker) == 1
        b = b.replace(marker, '            with _study.cpu("readback"):\n    ' + marker)
        marker = '        self.eplb_step()\n\n        return ModelRunnerOutput('
        assert b.count(marker) == 1
        b = b.replace(marker, '        self.eplb_step()\n        _study.finish()\n\n        return ModelRunnerOutput(')
        marker = 'import vllm.envs as envs\n'
        assert marker in b
        b = b.replace(marker, marker + 'from application.experiments.matrix_census.hooks import begin as study_begin\n')
    else:
        marker = '                    torch.profiler.ProfilerActivity.CPU,\n'
        assert b.count(marker) == 1
        b = b.replace(marker, '')
        start = b.index('    def profile(self, is_start: bool = True):\n')
        end = b.index('    def execute_dummy_batch(', start)
        b = b[:start] + '    def profile(self, is_start: bool = True):\n        from application.experiments.matrix_census.hooks import profile_control\n        profile_control(self, is_start)\n\n' + b[end:]
    _artifacts.write_text(overlay / f'{name}.py', b)
    _artifacts.write_text(HERE / f'{name}.patch', ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile=str(p), tofile=f'local/{name}.py')))
    records.append({'source': str(p), 'baseline_sha256': hashlib.sha256(a.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(b.encode()).hexdigest()})
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps(records, indent=2))
