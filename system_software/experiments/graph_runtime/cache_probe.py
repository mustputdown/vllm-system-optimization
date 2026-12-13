"""Source-level dispatch prototype, CPU isolation and conservative time bound.

Execute the actual pinned __call__ body with a stub replay to isolate Python
dispatch. This does not measure CUDA launch cost or justify a GPU speedup.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import ast, collections, contextlib, dataclasses, datetime, difflib, enum, hashlib, importlib.metadata, json, os, statistics, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
source = Path(importlib.metadata.distribution('vllm').locate_file('vllm/compilation/cuda_graph.py'))
text = _artifacts.read_text(source)
tree = ast.parse(text)
cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CUDAGraphWrapper'))
method = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__call__'))
original = ast.get_source_segment(text, method) + '\n'
anchor = '        if cudagraph_runtime_mode == CUDAGraphMode.NONE or '
offset = original.index(anchor)
fast = '        cached = self._last_replay_entry\n        if (not self.is_debugging_mode and cudagraph_runtime_mode == self.runtime_mode\n                and cached is not None and batch_descriptor == self._last_replay_key):\n            cached.cudagraph.replay()\n            return cached.output\n\n'
patched = original[:offset] + fast + original[offset:]
patched = patched.replace('        entry.cudagraph.replay()\n        return entry.output\n', '        self._last_replay_key = batch_descriptor\n        self._last_replay_entry = entry\n        entry.cudagraph.replay()\n        return entry.output\n')

class Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
Batch = collections.namedtuple('BatchDescriptor', 'num_tokens uniform_decode', defaults=[False])

@dataclasses.dataclass
class Entry:
    batch_descriptor: object
    cudagraph: object = None
    output: object = None
    input_addresses: object = None

class Graph:

    def __init__(self):
        self.calls = 0

    def replay(self):
        self.calls += 1

class Tensor:

    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return self.p

class Box:
    pass
ctx = Box()
ctx.batch_descriptor = Batch(128)
ctx.cudagraph_runtime_mode = Mode.PIECEWISE
counter = Box()
counter.num_cudagraph_captured = 0
fake_torch = Box()
fake_torch.Tensor = Tensor
fake_torch.cuda = Box()
fake_torch.cuda.CUDAGraph = Graph
fake_torch.cuda.graph = lambda *a, **k: contextlib.nullcontext()
logger = Box()
logger.debug = lambda *a: None
ns = {'get_forward_context': lambda: ctx, 'CUDAGraphMode': Mode, 'CUDAGraphEntry': Entry, 'torch': fake_torch, 'validate_cudagraph_capturing_enabled': lambda: None, 'ExitStack': contextlib.ExitStack, 'patch': None, 'weak_ref_tensors': lambda x: x, 'compilation_counter': counter, 'logger': logger}

def compile_method(s):
    namespace = dict(ns)
    exec(compile(s, str(source), 'exec'), namespace)
    return namespace['__call__']
base = compile_method(original)
candidate = compile_method(patched)

def wrapper():
    w = Box()
    w.runtime_mode = Mode.PIECEWISE
    w.is_debugging_mode = False
    w._last_replay_key = None
    w._last_replay_entry = None
    w.concrete_cudagraph_entries = {}
    w.runnable = lambda *a, **k: ('direct', a)
    w.graph_pool = None
    w.cudagraph_options = Box()
    w.cudagraph_options.debug_log_enable = False
    w.cudagraph_options.gc_disable = False
    w.cudagraph_options.weak_ref_output = True
    for m in [1, 2, 4] + list(range(8, 513, 8)):
        for uniform in [False, True]:
            k = Batch(m, uniform)
            w.concrete_cudagraph_entries[k] = Entry(k, Graph(), object(), [100])
    return w
checks = []
for key, mode, debug, pointer in [(Batch(128), Mode.PIECEWISE, False, 100), (Batch(64), Mode.PIECEWISE, False, 100), (Batch(64, True), Mode.PIECEWISE, False, 100), (Batch(128), Mode.NONE, False, 100), (Batch(128), Mode.FULL, False, 100), (Batch(128), Mode.PIECEWISE, True, 100), (Batch(128), Mode.PIECEWISE, True, 101)]:
    outcomes = []
    for fn in [base, candidate]:
        w = wrapper()
        w.is_debugging_mode = debug
        ctx.batch_descriptor = key
        ctx.cudagraph_runtime_mode = mode
        try:
            out = fn(w, Tensor(pointer))
            outcomes.append(('ok', 'direct' if isinstance(out, tuple) else 'graph'))
        except AssertionError:
            outcomes.append(('assert',))
    assert outcomes[0] == outcomes[1]
    checks.append({'key': list(key), 'mode': mode.name, 'debug': debug, 'pointer': pointer, 'outcome': outcomes[0]})
for fn in [base, candidate]:
    w = wrapper()
    ctx.batch_descriptor = Batch(777)
    ctx.cudagraph_runtime_mode = Mode.PIECEWISE
    fn(w, Tensor(100))
    fn(w, Tensor(100))
    assert w.concrete_cudagraph_entries[Batch(777)].cudagraph.calls == 1
trace = Path(os.environ.get('GRAPH_CACHE_CENSUS', str(ROOT / 'microarchitecture/experiments/matrix_coverage/runs/20261211T050643Z/baseline/steps.jsonl')))
shapes = [r['m'] for r in map(json.loads, _artifacts.read_text(trace).splitlines()) if r['mode'] == 'census' and r['m'] <= 512]
patterns = {'constant': [128] * 100000, 'observed': (shapes * (100000 // len(shapes) + 1))[:100000]}
rows = []
for name, pattern in patterns.items():
    pairs = []
    for rep in range(7):
        values = {}
        for label, fn in [('base', base), ('candidate', candidate)] if rep % 2 == 0 else [('candidate', candidate), ('base', base)]:
            w = wrapper()
            ctx.cudagraph_runtime_mode = Mode.PIECEWISE
            keys = [Batch(m) for m in pattern]
            start = time.perf_counter_ns()
            for key in keys:
                ctx.batch_descriptor = key
                fn(w)
            values[label] = (time.perf_counter_ns() - start) / len(keys)
        pairs.append(values)
    saved = statistics.median((v['base'] - v['candidate'] for v in pairs))
    rows.append({'pattern': name, 'pairs_ns_per_call': pairs, 'median_saved_ns_per_call': saved, 'estimated_saved_ms_per_29piece_step': saved * 29 / 1000000.0, 'scope': 'Stub replay isolates Python dispatch only; not GPU latency.'})
OUT = _artifacts.raw_directory(HERE / 'runs/cache-probes' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(OUT, parents=True)
_artifacts.write_text(OUT / 'original-call.py', original)
_artifacts.write_text(OUT / 'candidate-call.py', patched)
_artifacts.write_text(OUT / 'dispatch.patch', ''.join(difflib.unified_diff(original.splitlines(True), patched.splitlines(True), fromfile=str(source), tofile='prototype/__call__')))
result = {'source': str(source), 'source_sha256': hashlib.sha256(text.encode()).hexdigest(), 'behavior_checks': checks, 'capture_transition_checked': True, 'rows': rows, 'limitation': 'Isolated source method with stub CUDA replay; cache assumes captured entry map is not externally cleared. Not installed or enabled.'}
_artifacts.write_text(OUT / 'results.json', json.dumps(result, indent=2))
print(OUT)
print(json.dumps(rows, indent=2))
