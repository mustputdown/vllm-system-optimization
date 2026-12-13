"""GPU differential correctness and sampler-only timing, including fallback paths."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import importlib.util
import json
from pathlib import Path
import sys
import torch
from types import SimpleNamespace
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.logits_processor.state import LogitsProcessors
from vllm.v1.sample.logits_processor.builtin import LogitBiasLogitsProcessor, MinTokensLogitsProcessor
HERE = Path(__file__).resolve().parent

def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / 'overlay' / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Sampler()
baseline, patched = (load('reference_sampler', 'baseline_sampler.py'), load('candidate_sampler', 'sampler.py'))
torch.manual_seed(20261209)
checks, timings = ([], [])
for dtype in (torch.float16, torch.bfloat16, torch.float32):
    for batch, vocab in [(b, v) for b in (1, 32, 128) for v in (4096, 32000, 152064)]:
        x = torch.randn(batch, vocab, device='cuda', dtype=dtype)
        meta = SamplingMetadata(None, True, False, None, None, {}, None, True, None, torch.zeros(batch, device='cuda'), torch.zeros(batch, device='cuda'), torch.ones(batch, device='cuda'), [[] for _ in range(batch)], None, {}, LogitsProcessors())
        for case in ['random', 'ties', 'nan_inf', 'allowed_mask', 'bad_words', 'active_bias', 'min_tokens', 'logprobs', 'unknown_processor', 'penalties', 'inactive_builtins', 'random_sampling']:
            z = x.clone()
            m = SamplingMetadata(**vars(meta))
            if case == 'ties':
                z.fill_(0)
            if case == 'nan_inf':
                z[:, 0] = float('nan')
                z[:, 1] = float('inf')
                z[:, 2] = float('-inf')
            if case == 'allowed_mask':
                m.allowed_token_ids_mask = torch.zeros_like(z, dtype=torch.bool)
                m.allowed_token_ids_mask[:, 0] = True
            if case == 'bad_words':
                m.bad_words_token_ids = {0: [[0]]}
            if case == 'active_bias':
                p = LogitBiasLogitsProcessor(None, torch.device('cuda'), False)
                p.biases = {0: {0: 1.0}}
                p.logits_slice = (torch.tensor([0], device='cuda'), torch.tensor([0], device='cuda'))
                p.bias_tensor = torch.tensor([1.0], device='cuda')
                m.logitsprocs = LogitsProcessors(iter([p]))
            if case == 'min_tokens':
                p = MinTokensLogitsProcessor(None, torch.device('cuda'), False)
                p.min_toks = {0: (2, [], {0})}
                p.logits_slice = (torch.tensor([0], device='cuda'), torch.tensor([0], device='cuda'))
                m.logitsprocs = LogitsProcessors(iter([p]))
            if case == 'logprobs':
                m.max_num_logprobs = 3
            if case == 'unknown_processor':

                class Processor:

                    def is_argmax_invariant(self):
                        return False

                    def apply(self, y):
                        return y + torch.arange(y.shape[-1], device=y.device) * 1e-05
                m.logitsprocs = LogitsProcessors(iter([Processor()]))
            if case == 'inactive_builtins':
                m.logitsprocs = LogitsProcessors(iter([LogitBiasLogitsProcessor(None, torch.device('cuda'), False), MinTokensLogitsProcessor(None, torch.device('cuda'), False)]))
            if case == 'random_sampling':
                m.all_greedy = False
                m.all_random = True
                m.temperature = torch.ones(batch, device='cuda')
            if case == 'penalties':
                m.no_penalties = False
                m.prompt_token_ids = torch.zeros(batch, 2, device='cuda', dtype=torch.int64)
            state = torch.cuda.get_rng_state()
            a = baseline(z.clone(), m)
            torch.cuda.set_rng_state(state)
            b = patched(z.clone(), m)
            torch.testing.assert_close(a.sampled_token_ids, b.sampled_token_ids, rtol=0, atol=0)
            if a.logprobs_tensors is not None:
                torch.testing.assert_close(a.logprobs_tensors.logprobs, b.logprobs_tensors.logprobs, rtol=0, atol=0, equal_nan=True)
            checks.append({'dtype': str(dtype), 'batch': batch, 'vocab': vocab, 'case': case, 'passed': True})
        for label, sampler in [('baseline', baseline), ('patched', patched)]:
            for _ in range(5):
                sampler(x, meta)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                sampler(x, meta)
            end.record()
            torch.cuda.synchronize()
            timings.append({'dtype': str(dtype), 'batch': batch, 'vocab': vocab, 'variant': label, 'mean_ms': start.elapsed_time(end) / 50})
_artifacts.mkdir(Path(sys.argv[1]).parent, parents=True, exist_ok=True)
_artifacts.write_text(Path(sys.argv[1]), json.dumps({'checks': checks, 'timings': timings, 'passed': True}, indent=2))
print('Passed', len(checks), 'differential checks')
