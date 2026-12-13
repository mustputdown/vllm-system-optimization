"""Diagnostic-only real-shape census and stream-ordered GPU boundary markers.

No model math/dispatch changes. Never interpret these instrumented loads as
formal performance. CPU wall intervals include async waits, not CPU cycles.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from contextlib import contextmanager, nullcontext
import json, os, time
from pathlib import Path
import torch
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['V'])
def study_step_begin(P, V):
    tl.store(P, V)

@triton.jit(do_not_specialize=['V'])
def study_model_begin(P, V):
    tl.store(P, V)

@triton.jit(do_not_specialize=['V'])
def study_model_end(P, V):
    tl.store(P, V)

@triton.jit(do_not_specialize=['V'])
def study_step_end(P, V):
    tl.store(P, V)

class Census:

    def __init__(self):
        self.buffer = torch.empty(1, device='cuda', dtype=torch.int32)
        for fn in [study_step_begin, study_model_begin, study_model_end, study_step_end]:
            fn[1,](self.buffer, 0, num_warps=1)
        torch.cuda.synchronize()
        self.log = _artifacts.open_file(Path(os.environ['VLLM_CENSUS_LOG']), 'w', buffering=1024 * 1024)
        self.seq = 0

    def mark(self, fn, seq):
        fn[1,](self.buffer, seq, num_warps=1)

class Step:

    def __init__(self, runner, out):
        if not hasattr(runner, '_study_census'):
            runner._study_census = Census()
        self.owner = runner._study_census
        self.active = bool(getattr(runner, '_study_census_active', False)) and out.total_num_scheduled_tokens > 0
        self.markers = self.active and bool(getattr(runner, '_study_census_markers', False))
        self.mode = getattr(runner, '_study_census_mode', 'inactive')
        self.data = {}
        if not self.active:
            return
        self.owner.seq += 1
        self.seq = self.owner.seq
        prefill = 0
        for req_id, n in out.num_scheduled_tokens.items():
            req = runner.requests[req_id]
            prefill += min(n, max(0, len(req.prompt_token_ids) - req.num_computed_tokens))
        self.data = {'seq': self.seq, 'wall_start': time.time(), 'perf_start': time.perf_counter(), 'tokens': out.total_num_scheduled_tokens, 'prefill': prefill, 'decode': out.total_num_scheduled_tokens - prefill, 'requests': len(out.num_scheduled_tokens), 'markers': self.markers, 'mode': self.mode}
        if self.markers:
            self.owner.mark(study_step_begin, self.seq)

    @contextmanager
    def cpu(self, name):
        if not self.active:
            yield
            return
        start = time.perf_counter()
        scope = torch.profiler.record_function(f"study:{name}:seq={self.seq}:m={self.data.get('m', 0)}") if self.mode == 'cpu' else nullcontext()
        try:
            with scope:
                yield
        finally:
            self.data[name + '_start'] = start
            self.data[name + '_end'] = time.perf_counter()

    @contextmanager
    def model(self, m, mode, qmax):
        if not self.active:
            yield
            return
        self.data.update(m=int(m), cg=mode.name, qmax=int(qmax))
        if self.markers:
            self.owner.mark(study_model_begin, self.seq)
        with self.cpu('model_submit'):
            yield
        if self.markers:
            self.owner.mark(study_model_end, self.seq)

    @contextmanager
    def head(self, m):
        if self.active:
            self.data['head_m'] = int(m)
        with self.cpu('head_submit'):
            yield

    def finish(self):
        if not self.active:
            return
        if self.markers:
            self.owner.mark(study_step_end, self.seq)
        self.data['perf_end'] = time.perf_counter()
        self.data['wall_end'] = time.time()
        self.owner.log.write(json.dumps(self.data) + '\n')
        if self.seq % 32 == 0:
            self.owner.log.flush()

def begin(runner, out):
    return Step(runner, out)

def profile_control(worker, is_start):
    """Worker endpoint: log-only census or CUDA-only Kineto capture."""
    mode = _artifacts.read_text(Path(os.environ['VLLM_CENSUS_CONTROL'])).strip()
    runner = worker.model_runner
    if is_start:
        assert mode in ('census', 'cuda', 'cpu')
        worker._study_mode = mode
        if mode == 'cuda':
            worker.profiler.start()
        if mode == 'cpu':
            worker._study_cpu_profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False, with_stack=False, on_trace_ready=torch.profiler.tensorboard_trace_handler(os.environ['VLLM_CENSUS_CPU_TRACE'], use_gzip=True))
            worker._study_cpu_profiler.start()
        runner._study_census_active = True
        runner._study_census_markers = mode in ('cuda', 'cpu')
        runner._study_census_mode = mode
        worker._study_allocator_before = torch.cuda.memory_stats()
    else:
        after = torch.cuda.memory_stats()
        selected = ['allocation.all.allocated', 'allocation.all.freed', 'segment.all.allocated', 'segment.all.freed', 'allocated_bytes.all.current', 'reserved_bytes.all.current', 'num_alloc_retries', 'num_ooms', 'num_device_alloc', 'num_device_free']
        before = worker._study_allocator_before
        record = {'mode': worker._study_mode, 'wall_end': time.time(), 'before': {k: before[k] for k in selected if k in before}, 'after': {k: after[k] for k in selected if k in after}, 'delta': {k: after[k] - before[k] for k in selected if k in before and k in after}, 'note': 'Caching allocator request counts are not cudaMalloc calls; sampled at mode boundaries only.'}
        with _artifacts.open_file(Path(os.environ['VLLM_CENSUS_LOG']).with_name('allocator.jsonl'), 'a') as f:
            f.write(json.dumps(record) + '\n')
        runner._study_census_active = False
        runner._study_census_markers = False
        if worker._study_mode == 'cuda':
            worker.profiler.stop()
        if worker._study_mode == 'cpu':
            worker._study_cpu_profiler.stop()
        runner._study_census.log.flush()
