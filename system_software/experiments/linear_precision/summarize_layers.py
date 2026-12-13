"""Rebuild cross-layer summary, own-process indicators and workload tradeoff plot."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
p = argparse.ArgumentParser()
p.add_argument('w8a8', type=Path)
p.add_argument('w8a16', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
_artifacts.mkdir(a.output, parents=True, exist_ok=True)
r1 = json.loads(_artifacts.read_text(a.w8a8 / 'progress.json'))
r2 = json.loads(_artifacts.read_text(a.w8a16 / 'progress.json'))
specs = [('BF16', [x for x in r1 if x['phase'].startswith('baseline_')], a.w8a8 / 'baseline_before'), ('W8A8 FP8', [x for x in r1 if x['phase'] == 'fp8_candidate'], a.w8a8 / 'fp8_candidate'), ('W8A16 Marlin', [x for x in r2 if x['phase'] == 'weight_only'], a.w8a16 / 'weight_only')]
groups = []
for name, rows, directory in specs:
    q = json.loads(_artifacts.read_text(directory / 'quality.json'))
    text = _artifacts.read_text(directory / 'server.log')
    m = re.search('Model loading took ([\\d.]+) GiB', text)
    item = {'implementation': name, 'perf_repeats': len(rows), 'model_loading_GiB': float(m.group(1)) if m else None, **{k: statistics.mean((x[k] for x in rows)) for k in ['output_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms']}, 'gsm8k_correct': q['correct'], 'gsm8k_n': q['n'], 'gsm8k_accuracy': q['accuracy'], 'gsm8k_output_tokens_s': q['output_token_throughput'], 'gsm8k_duration_s': q['duration_s'], 'raw_directory': str(directory.resolve())}
    if _artifacts.exists(directory / 'trace-summary.json'):
        t = json.loads(_artifacts.read_text(directory / 'trace-summary.json'))[0]
        item['profile_kernel_busy_fraction'] = t['kernel_busy_fraction']
        item['profile_categories'] = t['category_shares']
    groups.append(item)
cpu = []
for run in [a.w8a8, a.w8a16]:
    for file in _artifacts.glob_files(run, '*/rate-*.metrics.jsonl'):
        samples = [json.loads(x) for x in _artifacts.read_text(file).splitlines()]
        samples = [x for x in samples if 'error' not in x]
        by = {}
        for sample in samples:
            for process in sample['processes']:
                by.setdefault(process['pid'], []).append(process)
        elapsed = samples[-1]['monotonic'] - samples[0]['monotonic']
        row = {'run': _artifacts.run_directory(run).name, 'phase': file.parent.name, 'file': file.name, 'elapsed_s': elapsed}
        for key in ['cpu_seconds', 'user_cpu_seconds', 'system_cpu_seconds', 'minor_faults', 'major_faults', 'voluntary_context_switches', 'involuntary_context_switches']:
            if all((key in values[0] for values in by.values())):
                row[key + '_delta'] = sum((v[-1][key] - v[0][key] for v in by.values()))
        row['average_cpu_cores'] = row.get('cpu_seconds_delta', 0) / elapsed
        row['sum_process_rss_peak_bytes'] = max((sum((x['rss_bytes'] for x in s['processes'])) for s in samples))
        cpu.append(row)
result = {'groups': groups, 'own_process_metrics': cpu, 'notes': ['BF16 comparison mean uses first study before/after 4 runs; follow-up also has adjacent restored baseline.', 'GSM8K EOS output lengths differ; its token throughput is not identical-work speedup.', 'RSS sums may double-count shared pages; context switches from /proc/PID/status are leader-thread counters.', 'Kernel busy interval is not SM utilization; no successful GPU hardware counters were collected.']}
_artifacts.write_text(a.output / 'cross-layer.json', json.dumps(result, indent=2))
with _artifacts.open_file(a.output / 'own-process-metrics.csv', 'w', newline='') as f:
    fields = list(dict.fromkeys((k for row in cpu for k in row)))
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(cpu)
os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(a.output) / '.matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, key, label in zip(axes.flat, ['p95_tpot_ms', 'output_throughput', 'gsm8k_accuracy', 'gsm8k_output_tokens_s'], ['ShareGPT TPOT p95 (ms)', 'ShareGPT output token/s', 'Observed GSM8K test accuracy (%)', 'GSM8K output token/s (EOS lengths vary)']):
    values = [x[key] * (100 if key == 'gsm8k_accuracy' else 1) for x in groups]
    ax.bar([x['implementation'] for x in groups], values, color=['tab:blue', 'tab:orange', 'tab:green'])
    ax.set_ylabel(label)
    ax.grid(axis='y', alpha=0.25)
    if key == 'gsm8k_accuracy':
        ax.set_ylim(80, 95)
fig.suptitle('Same GPU: performance and quality tradeoffs across two workloads')
fig.tight_layout()
fig.savefig(_artifacts.output_file(a.output / 'cross-layer-tradeoffs.png'), dpi=180)
plt.close(fig)
print(json.dumps(groups, indent=2))
