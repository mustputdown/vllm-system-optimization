"""Attribute full-workload CUDA graph kernels using real executor shapes.

The four stream-ordered marker sequences must match the logged steps exactly.
Linear roles are assigned only if the known Qwen 28*(QKV,O,gate/up,down)
execution order has exactly 112 main GEMM kernels, with fusion placement checked.
Unresolved groups remain unassigned instead of silently guessing their shapes.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse, bisect, collections, csv, gzip, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from microarchitecture.experiments.decode_profile.analyze import category, union_length
MARKERS = ['study_step_begin', 'study_model_begin', 'study_model_end', 'study_step_end']
ROLES = [('qkv', 4608, 3584), ('attention_out', 3584, 3584), ('gate_up', 37888, 3584), ('down', 3584, 18944)]

def is_reduction(e):
    return any((s in e['name'].lower() for s in ('splitkreduce', 'split_k_reduce')))

def is_fused(e):
    return e['name'] in ('kernel', 'Kernel') or e['name'].lower() == 'pairdot_swiglu'

def is_primary(e):
    return (category(e['name']) == 'GEMM/GEMV' or is_fused(e)) and (not is_reduction(e))

def summarize_cpu(records):
    output = {}
    for stage in ['all', 'pure_decode', 'prefill_mixed']:
        rows = [r for r in records if stage == 'all' or (r['prefill'] == 0) == (stage == 'pure_decode')]
        group = {'steps': len(rows)}
        for key in ['prepare', 'model_submit', 'head_submit', 'readback']:
            vals = [1000 * (r[key + '_end'] - r[key + '_start']) for r in rows if key + '_end' in r]
            if vals:
                group[key] = {'sum_ms': sum(vals), 'mean_ms': statistics.mean(vals), 'p95_ms': sorted(vals)[int(0.95 * (len(vals) - 1))]}
        group['m_histogram'] = dict(collections.Counter((r['m'] for r in rows)))
        output[stage] = group
    return output

def analyze(run, phase):
    folder = run / phase
    phase_meta = json.loads(_artifacts.read_text(folder / 'phase.json')) if _artifacts.exists(folder / 'phase.json') else {}
    records = [json.loads(line) for line in _artifacts.read_text(folder / 'steps.jsonl').splitlines()]
    logs = [r for r in records if r['mode'] == 'cuda']
    files = list(_artifacts.glob_files(folder / 'cuda-traces', '*.gz'))
    assert len(files) == 1, files
    with gzip.open(_artifacts.artifact_file(files[0]), 'rt') as f:
        trace = json.load(f)
    events = trace['traceEvents']
    kernels = sorted([e for e in events if e.get('cat') == 'kernel' and e.get('dur', 0) > 0], key=lambda e: e['ts'])
    markers = {name: [(i, e) for i, e in enumerate(kernels) if e['name'] == name] for name in MARKERS}
    counts = {name: len(v) for name, v in markers.items()}
    assert set(counts.values()) == {len(logs)}, (counts, len(logs))
    table = json.loads(_artifacts.read_text(ROOT / 'data/calibration/bf16_cublaslt/tuning.json'))['entries']
    nonmarkers = [e for e in kernels if e['name'] not in MARKERS]
    total_us = sum((e['dur'] for e in nonmarkers))
    start = min((e['ts'] for e in kernels))
    end = max((e['ts'] + e['dur'] for e in kernels))
    busy, _ = union_length([(e['ts'], e['ts'] + e['dur']) for e in nonmarkers])
    activity = [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset') and e.get('dur', 0) > 0]
    device_busy, _ = union_length([(e['ts'], e['ts'] + e['dur']) for e in activity])
    groups = collections.defaultdict(lambda: {'calls': 0, 'gpu_us': 0.0, 'main_gpu_us': 0.0, 'reduction_gpu_us': 0.0, 'step_count': 0})
    steps = []
    unassigned = []
    outside = []
    all_categories = collections.Counter()
    shape_samples = []
    seen_examples = set()
    for e in nonmarkers:
        all_categories['Fused gate/up/SwiGLU' if is_fused(e) else category(e['name'])] += e['dur']
    for idx, row in enumerate(logs):
        entries = [markers[name][idx] for name in MARKERS]
        assert all((entries[i][0] < entries[i + 1][0] for i in range(3))), (row, entries)
        (si, s), (bi, b), (ei, e), (ti, t) = entries
        model = kernels[bi + 1:ei]
        linear = [x for x in model if is_primary(x)]
        reductions = {id(x): [] for x in linear}
        current = None
        for x in model:
            if is_primary(x):
                current = x
            elif is_reduction(x) and current is not None:
                reductions[id(current)].append(x)
        fused_expected = 32 <= row['m'] <= 2048 if phase_meta.get('pairdot') else phase == 'fusion' and row['m'] in (32, 64)
        valid = len(linear) == 112 and all((is_fused(x) == (fused_expected and i % 4 == 2) for i, x in enumerate(linear)))
        stage = 'pure_decode' if row['prefill'] == 0 else 'prefill_mixed'
        model_us = sum((x['dur'] for x in model if x['name'] not in MARKERS))
        d = {'seq': row['seq'], 'm': row['m'], 'tokens': row['tokens'], 'prefill': row['prefill'], 'head_m': row.get('head_m'), 'stage': stage, 'cg': row['cg'], 'model_kernel_us': model_us, 'model_span_us': e['ts'] - (b['ts'] + b['dur']), 'step_span_us': t['ts'] - (s['ts'] + s['dur']), 'valid_role_order': valid, 'linear_count': len(linear), 'after_model_kernel_us': sum((x['dur'] for x in kernels[ei + 1:ti] if x['name'] not in MARKERS))}
        if idx + 1 < len(logs):
            d['next_step_gap_us'] = markers['study_step_begin'][idx + 1][1]['ts'] - (t['ts'] + t['dur'])
        steps.append(d)
        after_linear = [x for x in kernels[ei + 1:ti] if is_primary(x)]
        d['head_linear_count'] = len(after_linear)
        if len(after_linear) == 1 and row.get('head_m'):
            head = after_linear[0]
            key = (row['head_m'], 'lm_head', 152064, 3584, stage, 'HEAD_DIRECT')
            head_reduce = sum((x['dur'] for x in kernels[ei + 1:ti] if is_reduction(x)))
            group = groups[key]
            group['calls'] += 1
            group['gpu_us'] += head['dur'] + head_reduce
            group['step_count'] += 1
            group['main_gpu_us'] += head['dur']
            group['reduction_gpu_us'] += head_reduce
        if not valid:
            unassigned.append({'seq': row['seq'], 'm': row['m'], 'linear_count': len(linear), 'linear_gpu_us': sum((x['dur'] for x in linear)), 'names': dict(collections.Counter((x['name'] for x in linear)))})
            continue
        for i, x in enumerate(linear):
            role, n, k = ROLES[i % 4]
            key = (row['m'], role, n, k, stage, row['cg'])
            reduction_us = sum((y['dur'] for y in reductions[id(x)]))
            g = groups[key]
            g['calls'] += 1
            g['gpu_us'] += x['dur'] + reduction_us
            g['step_count'] += 1 / 28
            g['main_gpu_us'] += x['dur']
            g['reduction_gpu_us'] += reduction_us
            if (row['m'], role) not in seen_examples and len(shape_samples) < 500:
                seen_examples.add((row['m'], role))
                shape_samples.append({'seq': row['seq'], 'm': row['m'], 'role': role, 'n': n, 'k': k, 'kernel': x['name'], 'grid': x['args'].get('grid'), 'block': x['args'].get('block'), 'reduction_kernels': [y['name'] for y in reductions[id(x)]]})
    rows = []
    for (m, role, n, k, stage, cg), g in groups.items():
        rows.append({'m': m, 'role': role, 'n': n, 'k': k, 'stage': stage, 'cg': cg, **g, 'mean_us': g['gpu_us'] / g['calls'], 'fusion_hit': role == 'gate_up' and m in (32, 64), 'lt_hit': f'{m},{n},{k}' in table, 'kernel_time_share': g['gpu_us'] / total_us})
    rows.sort(key=lambda r: r['gpu_us'], reverse=True)
    up = sum((r['gpu_us'] for r in rows if r['role'] == 'gate_up'))
    hit = sum((r['gpu_us'] for r in rows if r['fusion_hit']))
    coverage = {'all_nonmarker_kernel_us': total_us, 'attributed_linear_us': sum((r['gpu_us'] for r in rows)), 'gate_up_us': up, 'fusion_shape_us': hit, 'fusion_fraction_of_up': hit / up if up else None, 'fusion_fraction_of_all_kernels': hit / total_us, 'fusion_fraction_of_capture_span': hit / (end - start), 'fusion_step_fraction': sum((r['m'] in (32, 64) for r in logs)) / len(logs), 'lt_shape_us': sum((r['gpu_us'] for r in rows if r['lt_hit'])), 'unassigned_steps': len(unassigned), 'unassigned_linear_us': sum((r['linear_gpu_us'] for r in unassigned))}
    result = {'phase': phase, 'trace': str(files[0]), 'real_logged_steps': len(logs), 'markers': counts, 'trace_kernel_span_ms': (end - start) / 1000, 'nonmarker_kernel_busy_fraction': busy / (end - start), 'all_device_activity_busy_fraction': device_busy / (end - start), 'marker_gpu_us': sum((e['dur'] for e in kernels if e['name'] in MARKERS)), 'category_gpu_us': dict(all_categories), 'coverage': coverage, 'shape_rows': rows, 'unassigned': unassigned, 'host_census': summarize_cpu([r for r in records if r['mode'] == 'census']), 'host_cuda_profile': summarize_cpu(logs), 'steps': steps, 'shape_examples': shape_samples, 'method': 'Actual executor M after padding; static Qwen N/K and forward order only assigned when 112 main calls and fused placement validate.', 'limitations': ['Diagnostic time includes marker/profiler overhead; not formal speedup.', 'GPU kernel interval coverage is not SM occupancy; kernel-free time can include copies or CPU/admission waits.', 'Host intervals are elapsed wall time including waits, not CPU cycles.', 'Census and profiled shape distributions must be compared for profiling perturbation.']}
    _artifacts.write_text(folder / 'analysis.json', json.dumps(result, indent=2))
    with _artifacts.open_file(folder / 'matrix-shapes.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['m'])
        writer.writeheader()
        writer.writerows(rows)
    print(phase, 'steps', len(logs), 'unassigned', len(unassigned), 'coverage', json.dumps(coverage), flush=True)
    return result
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--phase')
    args = p.parse_args()
    for phase in [args.phase] if args.phase else ['baseline', 'fusion']:
        analyze(args.run.resolve(), phase)
