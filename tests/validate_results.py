"""CPU-only independent audit of submitted evidence; never starts a service.

Uses the standard library. Writes audit products to the selected output directory, leaves historic runs intact.
"""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse
import os
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
import re
import statistics
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cache/checks/results'
METRICS = ('output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms')
RUNS = {'application': 'application/experiments/pairdot/runs/20261211T071724Z', 'heldout': 'application/experiments/pairdot_holdout/runs/20261211T073529Z', 'graph': 'application/experiments/graph_modes/runs/20261211T091537Z'}
DOCS = ['README.md', 'environment/README.md', 'environment/environment.json', 'environment/requirements-measured.txt']

def read(path):
    return json.loads(_artifacts.read_text(path))

def close(a, b, label):
    if not math.isclose(a, b, rel_tol=1e-09, abs_tol=1e-08):
        raise ValueError(f'{label}: {a} != {b}')

def require(condition, label):
    if not condition:
        raise ValueError(label)

def percentile(values, q):
    values = sorted(values)
    at = (len(values) - 1) * q / 100
    low, high = (math.floor(at), math.ceil(at))
    return values[low] + (values[high] - values[low]) * (at - low)

def numeric_answer(text):
    matches = re.findall('####\\s*\\$?\\s*([-+]?\\d[\\d,]*(?:\\.\\d+)?)', text)
    return str(Decimal(matches[-1].replace(',', '')).normalize()) if matches else None

def mean_metrics(rows, workload, phase=None):
    chosen = [r for r in rows if r['workload'] == workload and (r['phase'] == phase if phase else r['phase'].startswith('baseline_'))]
    require(bool(chosen), f'missing phase {phase}/{workload}')
    return {key: statistics.mean((r[key] for r in chosen)) for key in METRICS}

def audit_run(folder, expected_windows, expected_requests):
    status = read(folder / 'status.json')
    require(status['status'] == 'completed', str(folder))
    rows = read(folder / 'progress.json')
    work = read(folder / 'workloads.json')
    require(len(rows) == expected_windows, 'window count')
    total = 0
    seen = set()
    for row in rows:
        key = (row['phase'], row['workload'], row['repeat'])
        require(key not in seen, f'duplicate window {key}')
        seen.add(key)
        path = folder / row['phase'] / f"{row['workload']}-rep{row['repeat']}.json"
        raw = read(path)
        spec = work[row['workload']]
        require(len(raw['requests']) == raw['completed'] == len(spec['requests']), str(path))
        require(raw['validated'] and row['preemptions'] == 0, str(path))
        for result, item, arrival in zip(raw['requests'], spec['requests'], spec['arrivals_s']):
            require(result['id'] == item['id'], 'request identity')
            close(result['arrival_s'], arrival, 'arrival')
            require(result['usage']['prompt_tokens'] == len(item['prompt_ids']), 'input work')
            require(result['usage']['completion_tokens'] == item['output_tokens'], 'output work')
            require(result['text_sha256'] == hashlib.sha256(result['text'].encode()).hexdigest(), 'text hash')
            close((result['e2e_ms'] - result['ttft_ms']) / (item['output_tokens'] - 1), result['tpot_ms'], 'per-request TPOT')
        actual_tps = sum((r['usage']['completion_tokens'] for r in raw['requests'])) / raw['duration_s']
        close(actual_tps, raw['output_token_throughput'], 'raw throughput')
        close(actual_tps, row['output_token_throughput'], 'progress throughput')
        for metric in ('ttft_ms', 'tpot_ms', 'e2e_ms'):
            for q in (50, 95, 99):
                name = f'p{q}_{metric}'
                value = percentile([r[metric] for r in raw['requests']], q)
                close(value, raw['summaries']['all'][name], name)
                close(value, row[name], 'progress ' + name)
        total += raw['completed']
    require(total == expected_requests == status['completed_requests'], 'request total')
    qa = {}
    for path in sorted(_artifacts.glob_files(folder, '*/gsm8k.json')):
        q = read(path)
        require(len(q['requests']) == q['n'] == 1319, 'quality size')
        truth = [json.loads(line) for line in _artifacts.read_text(ROOT / 'data/raw/gsm8k_test.jsonl').splitlines()]
        require(len(truth) == 1319, 'ground truth size')
        for r, original in zip(q['requests'], truth):
            require(r['question'] == original['question'], 'ground truth question order')
            require(r['expected'] == numeric_answer(original['answer']), 'ground truth answer')
            pred = numeric_answer(r['text'])
            require(pred == r['prediction'], 'parsed prediction')
            require((pred == r['expected']) == r['correct'], 'quality correctness')
        correct = sum((r['correct'] for r in q['requests']))
        require(correct == q['correct'], 'quality correct total')
        close(correct / 1319, q['accuracy'], 'accuracy')
        require(sum((r['prediction'] is None for r in q['requests'])) == q['format_failures'], 'format count')
        require(sum((r['finish_reason'] == 'length' for r in q['requests'])) == q['length_finishes'], 'length count')
        qa[path.parent.name] = {k: q[k] for k in ('n', 'correct', 'accuracy', 'format_failures', 'length_finishes')}
    return (rows, {'windows': len(rows), 'requests': total, 'quality': qa})

def audit_comparisons(comparisons, rows, graph=False, heldout=False):
    for item in comparisons:
        workload = item['workload']
        if graph:
            name = item['comparison']
            if name == 'full_increment_on_optimized':
                baseline = mean_metrics(rows, workload, 'optimized_piece')
                candidate = mean_metrics(rows, workload, 'optimized_full')
            else:
                baseline = mean_metrics(rows, workload)
                phase = name.removesuffix('_vs_original')
                candidate = mean_metrics(rows, workload, phase)
        else:
            baseline = mean_metrics(rows, workload)
            candidate = mean_metrics(rows, workload, 'combined' if heldout else item['phase'])
        for key in METRICS:
            close(baseline[key], item['reference' if graph else 'baseline'][key], 'comparison baseline')
            close(candidate[key], item['candidate'][key], 'comparison candidate')
            close(candidate[key] / baseline[key] - 1, item['relative'][key], 'comparison relative')

def main():
    _artifacts.mkdir(OUT, parents=True, exist_ok=True)
    app = read(ROOT / 'application/experiments/pairdot/runs/20261211T071724Z/analysis/summary.json')
    graph = read(ROOT / 'application/experiments/graph_modes/runs/20261211T091537Z/analysis/summary.json')
    result = {'status': 'passed', 'gpu_experiments_started': 0, 'formal_machine_proof_performed': False, 'runs': {}}
    all_rows = {}
    for name, counts in [('application', (44, 6699)), ('heldout', (14, 1568)), ('graph', (44, 6699))]:
        rows, audited = audit_run(ROOT / RUNS[name], *counts)
        all_rows[name] = rows
        result['runs'][name] = audited
    audit_comparisons(app['comparisons'], all_rows['application'])
    audit_comparisons(app['heldout']['comparisons'], all_rows['heldout'], heldout=True)
    audit_comparisons(graph['comparisons'], all_rows['graph'], graph=True)
    require(result['runs']['application']['quality'] == app['quality'], 'application quality summary')
    require(result['runs']['graph']['quality'] == graph['quality'], 'graph quality summary')
    for name, summary in [('application', app), ('graph', graph)]:
        require(not summary['default_enabled'], 'default must remain off')
        if name == 'graph':
            for comp, gate in summary['performance_gates'].items():
                rel = [r for r in summary['comparisons'] if r['comparison'] == comp]
                primary = next((r for r in rel if r['workload'] == 'sharegpt512'))['relative']['output_token_throughput']
                passed = primary >= 0.03 and all((r['relative']['output_token_throughput'] >= -0.02 for r in rel if r['workload'] != 'sharegpt512'))
                require(gate['performance_pass'] == passed == False, 'graph performance gate')
        else:
            require(not summary['performance_gate_passed'], 'application gate')
    for candidate, summary, folder_name in [('combined', app, 'application'), ('optimized_full', graph, 'graph'), ('original_full', graph, 'graph')]:
        folder = ROOT / RUNS[folder_name]
        qs = [read(folder / p / 'gsm8k.json')['requests'] for p in ['baseline_before', 'baseline_after', candidate]]
        delta = statistics.mean((c['correct'] - (a['correct'] + b['correct']) / 2 for a, b, c in zip(*qs)))
        target = summary['quality_difference'] if folder_name == 'application' else summary['quality_differences'][candidate]
        close(delta, target['delta_accuracy'], 'paired quality delta')
    validation = read(ROOT / 'application/experiments/source_bf16_pairdot/runs/validation/20261211T065939Z/results.json')
    require(len(validation['numeric']) == 162 and len(validation['performance']) == 18, 'numeric validation count')
    close(max((r['nrmse'] for r in validation['numeric'])), validation['max_nrmse'], 'maximum NRMSE')
    require(all((validation[k] for k in ['fallback_equal', 'cuda_graph_equal', 'torch_compile_equal'])), 'validation checks')
    lines = ['# 最终数值索引（由已核验机器结果提取）', '', '生成此表不启动GPU，不重新测量。变化为候选/对照−1，延迟负数为改善。', '', '|负载|比较|基线token/s|候选token/s|吞吐变化|TPOT p95变化|E2E p95变化|', '|---|---|---:|---:|---:|---:|---:|']
    for item in graph['comparisons']:
        rel = item['relative']
        lines.append(f"|{item['workload']}|{item['comparison']}|{item['reference']['output_token_throughput']:.2f}|{item['candidate']['output_token_throughput']:.2f}|{rel['output_token_throughput']:+.2%}|{rel['p95_tpot_ms']:+.2%}|{rel['p95_e2e_ms']:+.2%}|")
    graph_link = os.path.relpath(ROOT / RUNS['graph'] / 'analysis/summary.json', OUT)
    app_link = os.path.relpath(ROOT / RUNS['application'] / 'analysis/summary.json', OUT)
    lines += ['', f'来源：[Graph机器汇总]({graph_link})。应用消融及独立验证另见[Pairdot机器汇总]({app_link})。']
    _artifacts.write_text(OUT / 'RESULTS.md', '\n'.join(lines) + '\n')
    links = 0
    for name in DOCS:
        path = ROOT / name
        require(path.is_file(), f'missing {name}')
        if path.suffix == '.md':
            for target in re.findall('\\]\\(([^)]+)\\)', _artifacts.read_text(path)):
                if '://' in target or target.startswith('#') or 'report/' in target:
                    continue
                target = target.split('#')[0]
                resolved = (path.parent / target).resolve()
                generated = {OUT / 'verification.json', OUT / 'artifact-manifest.json'}
                require(_artifacts.exists(resolved) or resolved in generated, f'broken link {name}: {target}')
                links += 1
    manifest_paths = DOCS + ['README.md', 'tests/validate_results.py', 'system_software/experiments/linear_precision/runs/20261210T152134Z/analysis/cross_layer/cross-layer.json', 'tools/run_graph_runtime_study.py', 'tools/run_matrix_coverage_study.py', 'application/experiments/source_bf16_pairdot/kernel.py', 'application/experiments/source_bf16_pairdot/runtime.py', 'application/experiments/data/pairdot/routing.json', 'data/calibration/bf16_cublaslt/tuning.json', 'application/experiments/graph_modes/runs/20261211T091537Z/analysis/summary.json', 'application/experiments/pairdot/runs/20261211T071724Z/analysis/summary.json']
    for name in RUNS.values():
        manifest_paths += [name + '/progress.json', name + '/workloads.json', name + '/plan.json']
    manifest_paths = [str(_artifacts.artifact_file(ROOT / name).relative_to(ROOT)) for name in manifest_paths]
    manifest = [{'path': name, 'bytes': _artifacts.stat(ROOT / name).st_size, 'sha256': hashlib.sha256(_artifacts.read_bytes(ROOT / name)).hexdigest()} for name in manifest_paths]
    _artifacts.write_text(OUT / 'artifact-manifest.json', json.dumps(manifest, indent=2) + '\n')
    result.update({'total_windows': sum((r['windows'] for r in result['runs'].values())), 'total_performance_requests': sum((r['requests'] for r in result['runs'].values())), 'quality_question_executions': sum((q['n'] for r in result['runs'].values() for q in r['quality'].values())), 'unique_gsm8k_questions': 1319, 'links_checked': links, 'comparisons_checked': len(app['comparisons']) + len(app['heldout']['comparisons']) + len(graph['comparisons']), 'numeric_validation_groups': 162, 'raw_measurements_recomputed': True, 'limitations': 'Audits recorded data; no new GPU measurements, machine semantic proof, continuous isolation proof or clean-environment installation test.'})
    _artifacts.write_text(OUT / 'verification.json', json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'runs'}, indent=2))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT,
                        help='Audit output directory (default: .cache/checks/results)')
    args = parser.parse_args()
    OUT = args.output.resolve()
    main()
