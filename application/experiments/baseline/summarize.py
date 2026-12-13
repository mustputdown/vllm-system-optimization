"""Summarize vLLM JSON results; preserve per-run percentiles (never pool them)."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(_artifacts.glob_files(args.run_dir, 'rate-*_rep-*.json')):
        if not re.fullmatch('rate-[0-9.]+_rep-[0-9]+\\.json', path.name):
            continue
        data = json.loads(_artifacts.read_text(path))
        rate, rep = path.stem.replace('rate-', '').split('_rep-')
        row = {'rate': float(rate), 'repeat': int(rep), 'file': path.name}
        for key in ['completed', 'duration', 'total_input_tokens', 'total_output_tokens', 'request_throughput', 'output_throughput', 'p50_ttft_ms', 'p95_ttft_ms', 'p99_ttft_ms', 'p50_tpot_ms', 'p95_tpot_ms', 'p99_tpot_ms', 'p50_e2el_ms', 'p95_e2el_ms', 'p99_e2el_ms']:
            row[key] = data[key]
        row['requests'] = len(data['errors'])
        row['failures'] = row['requests'] - row['completed']
        row['failure_rate'] = row['failures'] / row['requests']
        rows.append(row)
    if not rows:
        raise SystemExit('No completed result JSONs found')
    with _artifacts.open_file(args.run_dir / 'summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = ['request_throughput', 'output_throughput', 'p50_ttft_ms', 'p95_ttft_ms', 'p50_tpot_ms', 'p95_tpot_ms', 'p95_e2el_ms']
    lines = ['# 应用层基准结果', '', '表中各指标为重复运行的均值；延迟列是各轮分位数的均值，不是合并请求后的分位数。', '', '| 到达率 req/s | 轮数 | 成功/总数 | 实测 req/s | 输出 tok/s | TTFT p50/p95 ms | TPOT p50/p95 ms | E2EL p95 ms |', '|---:|---:|---:|---:|---:|---:|---:|---:|']
    aggregate = []
    for rate in sorted({r['rate'] for r in rows}):
        group = [r for r in rows if r['rate'] == rate]
        means = {m: statistics.mean((r[m] for r in group)) for m in metrics}
        std = {m: statistics.stdev((r[m] for r in group)) if len(group) > 1 else None for m in metrics}
        aggregate.append({'rate': rate, 'repeats': len(group), 'mean': means, 'sample_std': std})
        lines.append(f"| {rate:g} | {len(group)} | {sum((r['completed'] for r in group))}/{sum((r['requests'] for r in group))} | {means['request_throughput']:.2f} | {means['output_throughput']:.2f} | {means['p50_ttft_ms']:.2f}/{means['p95_ttft_ms']:.2f} | {means['p50_tpot_ms']:.2f}/{means['p95_tpot_ms']:.2f} | {means['p95_e2el_ms']:.2f} |")
    _artifacts.write_text(args.run_dir / 'aggregate.json', json.dumps(aggregate, indent=2) + '\n')
    _artifacts.write_text(args.run_dir / 'RESULTS.md', '\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, metric, title in zip(axes, ['output_throughput', 'p95_ttft_ms', 'p95_tpot_ms'], ['Output throughput (tok/s)', 'TTFT p95 (ms)', 'TPOT p95 (ms)']):
        ax.errorbar([x['rate'] for x in aggregate], [x['mean'][metric] for x in aggregate], yerr=[x['sample_std'][metric] or 0 for x in aggregate], marker='o', capsize=4)
        ax.set(xlabel='Offered request rate (req/s)', ylabel=title)
        ax.grid(alpha=0.25)
    fig.suptitle('vLLM baseline: mean +/- sample standard deviation across repeats')
    fig.tight_layout()
    fig.savefig(_artifacts.output_file(args.run_dir / 'baseline-curves.png'), dpi=180)
    plt.close(fig)
    print('\n'.join(lines))
if __name__ == '__main__':
    main()
