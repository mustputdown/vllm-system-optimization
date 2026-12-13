"""Summarize load-search evidence with queue, cache and preemption metrics."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import json
import math
import os
import statistics
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    rows = json.loads(_artifacts.read_text(args.run_dir / 'search-progress.json'))
    aggregates = []
    for rate in sorted({x['rate'] for x in rows}):
        group = [x for x in rows if x['rate'] == rate]
        means = {key: statistics.mean((x[key] for x in group)) for key in group[0] if key not in ('rate', 'repeat')}
        aggregates.append({'rate': rate, 'repeats': len(group), **means})
    for i, row in enumerate(aggregates):
        row['throughput_elasticity'] = None if i == 0 else math.log(row['output_throughput'] / aggregates[i - 1]['output_throughput']) / math.log(row['rate'] / aggregates[i - 1]['rate'])
    affected = [x for x in aggregates if x['repeats'] >= 3 and all((r['preemptions'] > 0 for r in rows if r['rate'] == x['rate']))]
    refined = None
    if affected:
        high = min((x['rate'] for x in affected))
        clean = [x['rate'] for x in aggregates if x['rate'] < high and x['repeats'] >= 3 and (x['preemptions'] == 0) and (x['max_waiting'] == 0)]
        if clean:
            refined = [max(clean), high]
    validations = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(args.run_dir, 'rate-*_rep-*.validation.json')]
    change = {'refined_interval_req_s': refined, 'validation_files': len(validations), 'all_workload_checks_passed': bool(validations) and all((all(x.values()) for x in validations)), 'interpretation': 'Observed onset of KV capacity pressure and preemption; not a unique exact threshold or maximum throughput.'}
    _artifacts.write_text(args.run_dir / 'change-point.json', json.dumps(change, indent=2) + '\n')
    with _artifacts.open_file(args.run_dir / 'load-summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    lines = ['# 加压搜索结果', '', '以下均为同档重复运行对应统计量的均值；延迟为每轮 p95 的均值，等待比例为活跃采样点中出现等待请求的比例。单轮粗扫档位不具有重复实验的稳定性证据。', '', '| req/s | 轮数 | 输出 token/s | TTFT p95 ms | TPOT p95 ms | E2EL p95 ms | 等待比例 | 最大等待数均值 | 抢占次数均值 |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in aggregates:
        lines.append(f"| {row['rate']:g} | {row['repeats']} | {row['output_throughput']:.1f} | {row['p95_ttft_ms']:.1f} | {row['p95_tpot_ms']:.2f} | {row['p95_e2el_ms']:.0f} | {row['queue_fraction']:.1%} | {row['max_waiting']:.1f} | {row['preemptions']:.1f} |")
    result = args.run_dir / 'search-result.json'
    if _artifacts.exists(result):
        lines += ['', '搜索记录：`' + _artifacts.read_text(result).strip().replace('\n', ' ') + '`']
    if refined:
        lines += ['', f'局部复测后的 KV 容量变化区间：({refined[0]:g}, {refined[1]:g}] req/s。低档三轮均无等待或抢占，高档三轮均发生抢占；精确阈值没有在本轮进一步测定。']
    expected = json.loads(_artifacts.read_text(args.run_dir / 'requests.json'))
    lines += ['', f"每轮 {len(expected)} 条请求，输入 {sum((x['input_tokens'] for x in expected)):,} token，输出 {sum((x['reference_output_tokens'] for x in expected)):,} token。", '', '解释限制：有限批次包含排空；离散队列采样不等于逐请求排队时长；未定义业务 SLO，因而不把候选拐点称为可承诺的最大服务容量。']
    _artifacts.write_text(args.run_dir / 'LOAD_RESULTS.md', '\n'.join(lines) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(args.run_dir) / '.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key, label in zip(axes, ['output_throughput', 'p95_ttft_ms', 'queue_fraction'], ['Output throughput (token/s)', 'TTFT p95 (ms)', 'Queue sample fraction']):
        for row in rows:
            ax.scatter(row['rate'], row[key], alpha=0.45, color='tab:blue')
        ax.plot([x['rate'] for x in aggregates], [x[key] for x in aggregates], marker='o', color='tab:blue')
        ax.set(xlabel='Offered request rate (req/s)', ylabel=label)
        ax.grid(alpha=0.25)
    fig.suptitle('Fixed 512-request workload: repeat values and rate-wise means')
    fig.tight_layout()
    fig.savefig(_artifacts.output_file(args.run_dir / 'load-knee.png'), dpi=180)
    plt.close(fig)
    evidence_rates = [r for r in (12, 16) if _artifacts.exists(args.run_dir / f'rate-{r}_rep-1.metrics.jsonl')]
    if len(evidence_rates) == 2:
        import datetime
        fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex='col')
        for col, rate in enumerate(evidence_rates):
            samples = [json.loads(x) for x in _artifacts.read_text(args.run_dir / f'rate-{rate}_rep-1.metrics.jsonl').splitlines()]
            samples = [x for x in samples if 'error' not in x]
            start = datetime.datetime.fromisoformat(samples[0]['utc'])
            times = [(datetime.datetime.fromisoformat(x['utc']) - start).total_seconds() for x in samples]
            axes[0, col].plot(times, [x['num_requests_running'] for x in samples], label='Running')
            axes[0, col].plot(times, [x['num_requests_waiting'] for x in samples], label='Waiting')
            axes[0, col].set(title=f'{rate} req/s, repeat 1', ylabel='Requests')
            axes[0, col].legend()
            axes[1, col].plot(times, [100 * x['kv_cache_usage_perc'] for x in samples])
            axes[1, col].set(ylabel='KV cache usage (%)', ylim=(0, 105))
            initial = samples[0]['num_preemptions_total']
            axes[2, col].plot(times, [x['num_preemptions_total'] - initial for x in samples])
            axes[2, col].set(ylabel='Cumulative preemptions', xlabel='Seconds since benchmark client launch')
            for row in range(3):
                axes[row, col].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(_artifacts.output_file(args.run_dir / 'queue-kv-evidence.png'), dpi=180)
        plt.close(fig)
    print('\n'.join(lines))
if __name__ == '__main__':
    main()
