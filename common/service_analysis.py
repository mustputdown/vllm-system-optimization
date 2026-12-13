"""Shared analysis for the fixed-work service measurement schema."""
import json
import statistics
from pathlib import Path
from common import artifacts as _artifacts
from common.analysis import write_aggregates


def analyze_steps(run):
    steps = []
    for directory in _artifacts.iter_files(run):
        if not directory.is_dir():
            continue
        path = directory / 'scheduler-steps.jsonl'
        if not _artifacts.exists(path):
            continue
        records = []
        for line in _artifacts.read_text(path).splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        for path in _artifacts.glob_files(directory, '*-rep*.json'):
            d = json.loads(_artifacts.read_text(path))
            s = [x for x in records if d['window_start'] <= x['wall_time'] <= d['window_end']]
            if s:
                caps = [x['cap'] for x in s]
                steps.append({'phase': directory.name, 'workload': d['workload'], 'repeat': d['repeat'], 'steps': len(s), 'cap_min': min(caps), 'cap_max': max(caps), 'unique_caps': len(set(caps)), 'mean_step_ms': statistics.mean((x['step_ms'] for x in s)), 'pure_decode_steps': sum((x['prefill_tokens'] == 0 and x['decode_tokens'] > 0 for x in s)), 'max_tokens': max((x['total_tokens'] for x in s)), 'all_budget_bounds': all((x['total_tokens'] <= x['cap'] for x in s))})
    _artifacts.write_text(run / 'step-summary.json', json.dumps(steps, indent=2))
    return steps


def write_service_results(run, title, notes):
    rows = json.loads(_artifacts.read_text(run / 'progress.json'))
    groups = write_aggregates(run, rows)
    analyze_steps(run)
    if _artifacts.exists(run / 'plan.json'):
        audit_service(run)
    lines = ['# ' + title, '', notes, '',
             '|阶段|负载|轮数|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in groups:
        lines.append(f"|{x['phase']}|{x['workload']}|{x['repeats']}|{x['output_token_throughput']:.1f}|{x['p95_ttft_ms']:.1f}|{x['p95_tpot_ms']:.2f}|{x['p95_e2e_ms']:.0f}|{x['preemptions']:.1f}|")
    _artifacts.write_text(run / 'RESULTS.md', '\n'.join(lines) + '\n')
    print('Analyzed', len(rows), 'windows')

import datetime

def audit_service(run):
    schedstat_valid = _artifacts.exists(run / 'sched_schedstats.txt') and _artifacts.read_text(run / 'sched_schedstats.txt').strip() == '1'
    workloads = json.loads(_artifacts.read_text(run / 'workloads.json'))
    records = []
    checks = []
    for phase in json.loads(_artifacts.read_text(run / 'plan.json'))['phases']:
        directory = run / phase['name']
        if not _artifacts.exists(directory):
            continue
        telemetry = []
        for line in _artifacts.read_text(directory / 'gpu-telemetry.jsonl').splitlines():
            d = json.loads(line)
            d['timestamp'] = datetime.datetime.fromisoformat(d['utc']).timestamp()
            telemetry.append(d)
        for path in sorted(_artifacts.glob_files(directory, '*-rep*.json')):
            d = json.loads(_artifacts.read_text(path))
            expected = workloads[d['workload']]['requests']
            got = d['requests']
            before = {x['pid']: x for x in d['process_before']}
            after = {x['pid']: x for x in d['process_after']}
            own = set(before) | set(after)
            foreign = set()
            util = []
            for t in telemetry:
                if not d['window_start'] <= t['timestamp'] <= d['window_end']:
                    continue
                if t['gpu']:
                    util.append(float(t['gpu'].split(',')[2]))
                for line in t['processes'].splitlines():
                    parts = line.split(',')
                    if len(parts) > 1 and parts[1].strip().isdigit() and (int(parts[1]) not in own):
                        foreign.add(int(parts[1]))
            work_ok = len(got) == len(expected) and all((a['id'] == b['id'] and a['usage']['prompt_tokens'] == len(b['prompt_ids']) and (a['usage']['completion_tokens'] == b['output_tokens']) for a, b in zip(got, expected)))
            checks.append({'phase': phase['name'], 'file': path.name, 'fixed_work': work_ok, 'observed_foreign_gpu_pids': sorted(foreign), 'zero_preemptions': d['preemptions'] == 0})
            cpu = sum((after[p]['cpu_seconds'] - before[p]['cpu_seconds'] for p in set(before) & set(after)))
            sb = {x['tid']: x for x in d.get('thread_schedstat_before', [])}
            sa = {x['tid']: x for x in d.get('thread_schedstat_after', [])}
            common = set(sb) & set(sa)
            runqueue_wait = sum((sa[t]['runqueue_wait_ns'] - sb[t]['runqueue_wait_ns'] for t in common)) / 1000000000.0 if common and schedstat_valid else None
            records.append({'thread_runqueue_wait_s': runqueue_wait, 'matched_threads': len(common), 'phase': phase['name'], 'workload': d['workload'], 'repeat': d['repeat'], 'cpu_seconds': cpu, 'cpu_cores_equivalent': cpu / d['duration_s'], 'gpu_util_samples': util, 'gpu_util_mean': statistics.mean(util) if util else None, 'classes': d['summaries']})
    summary = {'schedstat_wait_enabled': schedstat_valid, 'checks': checks, 'all_fixed_work': all((c['fixed_work'] for c in checks)), 'no_observed_foreign_gpu_processes': all((not c['observed_foreign_gpu_pids'] for c in checks)), 'all_zero_preemptions': all((c['zero_preemptions'] for c in checks)), 'runs': len(checks), 'completed_requests': sum((x['classes']['all']['count'] for x in records)), 'notes': 'CPU user+sys from common own PIDs, all threads; no CPU cycles. Telemetry every 5 s cannot rule out all unobserved interference. Classes are analysis labels, not policy inputs.'}
    _artifacts.write_text(run / 'audit.json', json.dumps(summary, indent=2))
    _artifacts.write_text(run / 'cpu-and-classes.json', json.dumps(records, indent=2))
    texts = []
    for name in workloads:
        reference = run / 'baseline_before' / f'{name}-rep1.json'
        if not _artifacts.exists(reference):
            continue
        a = json.loads(_artifacts.read_text(reference))['requests']
        for phase in json.loads(_artifacts.read_text(run / 'plan.json'))['phases']:
            for p in sorted(_artifacts.glob_files(run / phase['name'], f'{name}-rep*.json')):
                b = json.loads(_artifacts.read_text(p))['requests']
                texts.append({'phase': phase['name'], 'file': p.name, 'exact_text_matches': sum((x['text_sha256'] == y['text_sha256'] for x, y in zip(a, b))), 'requests': len(a)})
    _artifacts.write_text(run / 'text-diagnostics.json', json.dumps(texts, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'checks'}, indent=2))
    return summary


def compare_windows(rows, candidate, workloads, controls=('baseline_before', 'baseline_after')):
    """Compare fixed-work windows with adjacent control means, preserving repeats."""
    metrics = ('output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms')
    results = []
    for name in workloads:
        before = [r for r in rows if r['phase'] == controls[0] and r['workload'] == name]
        after = [r for r in rows if r['phase'] == controls[1] and r['workload'] == name]
        measured = [r for r in rows if r['phase'] == candidate and r['workload'] == name]
        base = {k: statistics.mean(r[k] for r in before + after) for k in metrics}
        values = {k: statistics.mean(r[k] for r in measured) for k in metrics}
        results.append({'workload': name, 'baseline': base, 'candidate': values,
                        'relative': {k: values[k] / base[k] - 1 for k in metrics},
                        'raw_tps': {'baseline_before': [r[metrics[0]] for r in before],
                                    'candidate': [r[metrics[0]] for r in measured],
                                    'baseline_after': [r[metrics[0]] for r in after]},
                        'candidate_all_above_all_baselines': min(r[metrics[0]] for r in measured) > max(r[metrics[0]] for r in before + after),
                        'baseline_throughput_drift': statistics.mean(r[metrics[0]] for r in after) / statistics.mean(r[metrics[0]] for r in before) - 1})
    return results


def paired_quality(run, candidate, seed, repeats=10000):
    """Bootstrap paired per-question differences against before/after controls."""
    import numpy as np
    phases = ('baseline_before', candidate, 'baseline_after')
    values = {p: json.loads(_artifacts.read_text(run / p / 'gsm8k.json')) for p in phases}
    ids = [[r.get('id', i) for i, r in enumerate(values[p]['requests'])] for p in phases]
    if ids[0] != ids[1] or ids[0] != ids[2]:
        raise ValueError('Quality questions do not match')
    a, c, b = [np.array([r['correct'] for r in values[p]['requests']], dtype=float) for p in phases]
    difference = c - (a + b) / 2
    rng = np.random.default_rng(seed)
    bootstrap = [rng.choice(difference, len(difference), replace=True).mean() for _ in range(repeats)]
    summary = {p: {k: values[p][k] for k in ('n', 'correct', 'accuracy', 'format_failures', 'length_finishes')} for p in phases}
    return summary, {'delta_accuracy': float(difference.mean()),
                     'paired_question_bootstrap_95': np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                     'limitation': 'Conditional on recorded outputs; batch/run variation not fully covered. CI containing zero does not prove strict no-loss.'}
