"""CPU wall scopes versus GPU activity, from a separate short diagnostic."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import bisect, collections, gzip, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from microarchitecture.experiments.decode_profile.analyze import union_length

def overlap(interval, merged, ends):
    start, end = interval
    i = bisect.bisect_right(ends, start)
    total = 0.0
    while i < len(merged) and merged[i][0] < end:
        total += max(0, min(end, merged[i][1]) - max(start, merged[i][0]))
        i += 1
    return total

def main(root, phase):
    folder = root / phase
    files = list(_artifacts.glob_files(folder / 'cpu-traces', '*.gz'))
    assert len(files) == 1
    with gzip.open(_artifacts.artifact_file(files[0]), 'rt') as f:
        trace = json.load(f)
    events = trace['traceEvents']
    kernels = [e for e in events if e.get('cat') == 'kernel' and e.get('dur', 0) > 0 and (not e['name'].startswith('study_'))]
    busy, merged = union_length([(e['ts'], e['ts'] + e['dur']) for e in kernels])
    ends = [b for a, b in merged]
    ranges = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation' and e['name'].startswith('study:')]
    scope = collections.defaultdict(list)
    for e in ranges:
        scope[e['name'].split(':')[1]].append(e)
    summaries = {}
    for name, es in scope.items():
        elapsed = sum((e['dur'] for e in es))
        gpu_overlap = sum((overlap((e['ts'], e['ts'] + e['dur']), merged, ends) for e in es))
        summaries[name] = {'count': len(es), 'elapsed_wall_ms': elapsed / 1000, 'mean_wall_ms': elapsed / len(es) / 1000, 'kernel_overlap_ms': gpu_overlap / 1000, 'kernel_overlap_fraction': gpu_overlap / elapsed}
    runtimes = [e for e in events if e.get('cat') == 'cuda_runtime']
    apis = collections.defaultdict(lambda: {'count': 0, 'wall_ms': 0.0})
    for e in runtimes:
        apis[e['name']]['count'] += 1
        apis[e['name']]['wall_ms'] += e.get('dur', 0) / 1000
    gaps = [(merged[i - 1][1], merged[i][0]) for i in range(1, len(merged)) if merged[i][0] - merged[i - 1][1] > 100]
    gap_scopes = {name: sum((overlap((e['ts'], e['ts'] + e['dur']), gaps, [b for a, b in gaps]) for e in es)) / 1000 for name, es in scope.items()}
    rows = [json.loads(x) for x in _artifacts.read_text(folder / 'steps.jsonl').splitlines()]
    cpu = {r['seq']: r for r in rows if r['mode'] == 'cpu'}
    stratified = {}
    for label in ['graph_eligible', 'large_m_direct']:
        es = [e for e in scope.get('model_submit', []) if (int(e['name'].rsplit('=', 1)[1]) <= 512) == (label == 'graph_eligible')]
        if es:
            stratified[label] = {'count': len(es), 'mean_model_submit_ms': statistics.mean((e['dur'] for e in es)) / 1000, 'total_model_submit_ms': sum((e['dur'] for e in es)) / 1000}
    result = {'phase': phase, 'trace': str(files[0]), 'scope_wall': summaries, 'cuda_runtime': dict(apis), 'large_gaps_over_100us': {'count': len(gaps), 'total_ms': sum((b - a for a, b in gaps)) / 1000, 'overlap_scope_ms': gap_scopes}, 'model_submission_by_shape': stratified, 'limitations': ['Elapsed CPU scopes include asynchronous GPU waits and tracing overhead; not CPU cycles or active CPU work.', 'GPU overlap with readback supports a dependency/wait explanation, not an exact CPU-compute/wait partition.', 'This trace is a separate short 16rps mixed workload; do not add its time to the full-workload CUDA trace.']}
    _artifacts.write_text(folder / 'cpu-analysis.json', json.dumps(result, indent=2))
    print(phase, json.dumps(summaries), flush=True)
if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    for phase in ['baseline', 'fusion']:
        main(root, phase)
