"""Actual graph calls/allocator requests and CPU/GPU paths by execution mode."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import bisect, collections, gzip, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from microarchitecture.experiments.matrix_coverage.cpu_analysis import main as cpu_analysis
run = Path(sys.argv[1]).resolve()
results = {}
for phase in ['baseline', 'optimized', 'full_baseline', 'full_optimized']:
    out = run / phase
    cpu_analysis(run, phase)
    steps = [json.loads(s) for s in _artifacts.read_text(out / 'steps.jsonl').splitlines()]
    cuda = [r for r in steps if r['mode'] == 'cuda']
    trace_file = next(_artifacts.glob_files(out / 'cuda-traces', '*.gz'))
    with gzip.open(_artifacts.artifact_file(trace_file), 'rt') as f:
        trace = json.load(f)
    events = trace['traceEvents']
    kernels = sorted([e for e in events if e.get('cat') == 'kernel'], key=lambda e: e['ts'])
    starts = [e for e in kernels if e['name'] == 'study_step_begin']
    ends = [e for e in kernels if e['name'] == 'study_step_end']
    assert len(starts) == len(ends) == len(cuda)
    apis = sorted([e for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')], key=lambda e: e['ts'])
    corr = {e['args'].get('correlation'): e for e in apis}
    times = [e['ts'] for e in apis]
    perstep = []
    for row, s, e in zip(cuda, starts, ends):
        a = corr[s['args']['correlation']]
        b = corr[e['args']['correlation']]
        calls = apis[bisect.bisect_left(times, a['ts']):bisect.bisect_right(times, b['ts'])]
        graph = [c for c in calls if c['name'].startswith('cudaGraphLaunch')]
        if not graph:
            graph = [c for c in calls if c['name'].startswith('cuGraphLaunch')]
        perstep.append({'seq': row['seq'], 'm': row['m'], 'mode': row['cg'], 'prefill': row['prefill'], 'graph_launches': len(graph), 'graph_api_wall_us': sum((c.get('dur', 0) for c in graph))})
    modes = {}
    for mode in sorted(set((r['mode'] for r in perstep))):
        rs = [r for r in perstep if r['mode'] == mode]
        modes[mode] = {'steps': len(rs), 'mean_graph_launches': statistics.mean((r['graph_launches'] for r in rs)), 'graph_api_wall_ms': sum((r['graph_api_wall_us'] for r in rs)) / 1000}
    allocator = {r['mode']: r for r in map(json.loads, _artifacts.read_text(out / 'allocator.jsonl').splitlines())}
    census = [r for r in steps if r['mode'] == 'census']
    host = {}
    for mode in sorted(set((r['cg'] for r in census))):
        rs = [r for r in census if r['cg'] == mode]
        host[mode] = {'steps': len(rs), 'mean_model_submit_ms': statistics.mean((1000 * (r['model_submit_end'] - r['model_submit_start']) for r in rs)), 'mean_readback_ms': statistics.mean((1000 * (r['readback_end'] - r['readback_start']) for r in rs))}
    gpu = json.loads(_artifacts.read_text(out / 'analysis.json'))
    total = gpu['coverage']['all_nonmarker_kernel_us']
    result = {'phase': phase, 'actual_graph_modes': modes, 'census_host_by_actual_mode': host, 'allocator': allocator, 'gpu_categories_fraction': {k: v / total for k, v in gpu['category_gpu_us'].items()}, 'gpu_kernel_busy_fraction': gpu['nonmarker_kernel_busy_fraction'], 'gpu_matrix_role_fraction': {role: sum((r['gpu_us'] for r in gpu['shape_rows'] if r['role'] == role)) / total for role in ['qkv', 'attention_out', 'gate_up', 'down', 'lm_head']}, 'cpu': json.loads(_artifacts.read_text(out / 'cpu-analysis.json')), 'perstep_launches': perstep, 'census_diagnostic_seconds': json.loads(_artifacts.read_text(out / 'census-requests.json'))['duration_s'], 'limitations': 'Diagnostic only; CPU intervals include waits; graph modes alter batch timing; allocator requests != cudaMalloc.'}
    _artifacts.write_text(out / 'runtime-analysis.json', json.dumps(result, indent=2))
    results[phase] = result
    print(phase, 'graph', modes, 'allocation requests', allocator['census']['delta'].get('allocation.all.allocated'), flush=True)
_artifacts.write_text(run / 'runtime-summary.json', json.dumps(results, indent=2))
