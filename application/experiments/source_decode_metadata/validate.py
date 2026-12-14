"""Differentially execute the actual patched CPU metadata source segment."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import ast
import json
from pathlib import Path
import statistics
import platform
import sys
from types import MethodType
import time
from types import SimpleNamespace as NS
import numpy as np
HERE = Path(__file__).resolve().parent

def extract(path):
    source = _artifacts.read_text(path)
    start = source.index('        # Get the number of scheduled tokens for each request.', source.index('    def _prepare_inputs('))
    end = source.index('        # Calculate M-RoPE positions.', start)
    segment = '\n'.join((line[8:] for line in source[start:end].splitlines()))
    text = 'def prepare(self, scheduler_output, num_reqs, total_num_scheduled_tokens):\n' + ''.join(('    ' + line + '\n' for line in segment.splitlines())) + '    return req_indices, cu_num_tokens, positions_np\n'
    ns = {'np': np}
    exec(compile(text, str(path), 'exec'), ns)
    ast.parse(source)
    return ns['prepare']
source = _artifacts.read_text(HERE / 'overlay/baseline_gpu_model_runner.py')
cls = next((n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'GPUModelRunner'))
helper = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_get_cumsum_and_arange'))
ns = {'np': np}
exec('from __future__ import annotations\n' + ast.unparse(helper), ns)
original_helper = ns['_get_cumsum_and_arange']
before = extract(HERE / 'overlay/baseline_gpu_model_runner.py')
after = extract(HERE / 'overlay/gpu_model_runner.py')
rng = np.random.default_rng(20261210)
checks = []
for n in [1, 2, 8, 32, 64, 128, 256]:
    for kind in ['single', 'mixed', 'prefill', 'zeros']:
        for rep in range(25):
            tokens = np.ones(n, dtype=np.int32) if kind == 'single' else rng.integers(1, 33 if kind == 'prefill' else 9, n, dtype=np.int32)
            if kind == 'zeros':
                tokens[:] = rng.integers(0, 2, n, dtype=np.int32)
                tokens[0] = 1
            computed = rng.choice(np.array([0, 31, 4095, 1048576, 2147483646], dtype=np.int32), n)
            ids = [f'r{x}' for x in rng.permutation(n)]
            obj = NS(arange_np=np.arange(8192, dtype=np.int64), positions_np=np.zeros(8192, dtype=np.int64), input_batch=NS(req_ids=ids, num_computed_tokens_cpu=computed))
            obj._get_cumsum_and_arange = MethodType(original_helper, obj)
            output = NS(num_scheduled_tokens=dict(zip(ids, map(int, tokens))))
            expected = tuple((a.copy() for a in before(obj, output, n, int(tokens.sum()))))
            actual = after(obj, output, n, int(tokens.sum()))
            checks.append(all((np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(expected, actual))))
assert all(checks)
measurements = []
for n in [1, 32, 128, 256]:
    ids = [f'r{i}' for i in range(n)]
    obj = NS(arange_np=np.arange(8192, dtype=np.int64), positions_np=np.zeros(8192, dtype=np.int64), input_batch=NS(req_ids=ids, num_computed_tokens_cpu=np.arange(n, dtype=np.int32)))
    obj._get_cumsum_and_arange = MethodType(original_helper, obj)
    output = NS(num_scheduled_tokens=dict.fromkeys(ids, 1))
    times = {name: [] for name in ['before', 'after']}
    for rep in range(9):
        for name, fn in [('before', before), ('after', after)] if rep % 2 == 0 else [('after', after), ('before', before)]:
            for _ in range(100):
                fn(obj, output, n, n)
            start = time.perf_counter_ns()
            for _ in range(5000):
                fn(obj, output, n, n)
            times[name].append((time.perf_counter_ns() - start) / 5000 / 1000)
    measurements.append({'batch': n, 'before_median_us': statistics.median(times['before']), 'after_median_us': statistics.median(times['after']), 'raw_us': times})
result = {'seed': 20261210, 'cases': len(checks), 'all_equal': all(checks), 'scope': 'actual CPU source segment, not GPU/full model or end-to-end equivalence', 'measurements': measurements, 'environment': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform()}}
_artifacts.mkdir(HERE / 'runs/validation', parents=True, exist_ok=True)
_artifacts.write_text(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'runs/validation/unit-results.json', json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
