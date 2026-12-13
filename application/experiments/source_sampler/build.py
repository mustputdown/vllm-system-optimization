"""Create a reviewable, process-local vLLM source overlay; never edit site-packages."""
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
if importlib.metadata.version('vllm') != '0.10.1':
    raise SystemExit('This patch is reviewed for vLLM 0.10.1 only')
source = Path(importlib.metadata.distribution('vllm').locate_file('vllm/v1/sample/sampler.py'))
old = _artifacts.read_text(source)
anchor = '        num_logprobs = sampling_metadata.max_num_logprobs\n'
assert old.count(anchor) == 1
imports = 'from vllm.v1.sample.logits_processor.builtin import (LogitBiasLogitsProcessor,\n                                                       MinTokensLogitsProcessor)\n'
fast = '        # Lossless specialization: widening fp16/bf16 preserves argmax.\n        # Unknown processors, constraints, penalties and logprobs keep the old path.\n        if (sampling_metadata.all_greedy and not sampling_metadata.all_random\n                and sampling_metadata.max_num_logprobs is None\n                and sampling_metadata.no_penalties\n                and sampling_metadata.allowed_token_ids_mask is None\n                and not sampling_metadata.bad_words_token_ids\n                and logits.dtype in (torch.float16, torch.bfloat16)\n                and all((type(p) is LogitBiasLogitsProcessor and not p.biases)\n                        or (type(p) is MinTokensLogitsProcessor and not p.min_toks)\n                        for p in sampling_metadata.logitsprocs.non_argmax_invariant)):\n            sampled = self.greedy_sample(logits).to(torch.int32)\n            return SamplerOutput(sampled_token_ids=sampled.unsqueeze(-1),\n                                 logprobs_tensors=None)\n\n'
new = old.replace('import torch.nn as nn\n', 'import torch.nn as nn\n' + imports).replace(anchor, fast + anchor)
out = HERE / 'overlay'
_artifacts.mkdir(out, exist_ok=True)
_artifacts.write_text(out / 'sampler.py', new)
_artifacts.write_text(out / 'baseline_sampler.py', old)
_artifacts.write_text(HERE / 'sampler.patch', ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile='vllm/v1/sample/sampler.py', tofile='vllm/v1/sample/sampler.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'version': '0.10.1', 'source': str(source), 'baseline_sha256': hashlib.sha256(old.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(new.encode()).hexdigest()}, indent=2))
print('Created local source overlay and patch')
