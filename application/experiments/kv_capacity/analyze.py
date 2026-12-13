"""Aggregate finite-batch A/B/A observations without pooling percentiles."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import json
import os
import re
import statistics
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    rows = json.loads(_artifacts.read_text(args.run_dir / 'progress.json'))
    for row in rows:
        path = args.run_dir / row['phase'] / f"rate-{row['rate']}_rep-{row['repeat']}.metrics.jsonl"
        samples = [json.loads(x) for x in _artifacts.read_text(path).splitlines()]
        samples = [x for x in samples if 'error' not in x]
        processes = {}
        for sample in samples:
            for proc in sample['processes']:
                processes.setdefault(proc['pid'], []).append((sample['monotonic'], proc['cpu_seconds']))
        elapsed = samples[-1]['monotonic'] - samples[0]['monotonic']
        row['server_cpu_cores_mean'] = sum((v[-1][1] - v[0][1] for v in processes.values())) / max(elapsed, 0.001)
    aggregates = []
    numeric = [k for k in rows[0] if k not in ('phase', 'memory_budget', 'rate', 'repeat', 'stage_metric_count_valid')]
    for phase, rate in dict.fromkeys(((x['phase'], x['rate']) for x in rows)):
        group = [x for x in rows if x['phase'] == phase and x['rate'] == rate]
        aggregate = {'phase': phase, 'rate': rate, 'memory_budget': group[0]['memory_budget'], 'repeats': len(group)}
        aggregate.update({key: statistics.mean((x[key] for x in group if x[key] is not None)) if any((x[key] is not None for x in group)) else None for key in numeric})
        aggregate['ttft_p95_std_ms'] = statistics.stdev((x['p95_ttft_ms'] for x in group)) if len(group) > 1 else None
        aggregates.append(aggregate)
    for filename, data in [('summary.csv', rows), ('aggregate.csv', aggregates)]:
        with _artifacts.open_file(args.run_dir / filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    _artifacts.write_text(args.run_dir / 'aggregate.json', json.dumps(aggregates, indent=2))
    capacities = {}
    for phase in dict.fromkeys((x['phase'] for x in rows)):
        text = _artifacts.read_text(args.run_dir / phase / 'server.log')
        match = re.search('GPU KV cache size: ([\\d,]+) tokens', text)
        memory = re.search('Available KV cache memory: ([\\d.]+) GiB', text)
        capacities[phase] = {'tokens': int(match.group(1).replace(',', '')) if match else None, 'GiB': float(memory.group(1)) if memory else None}
    validations = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(args.run_dir, '*/rate-*.validation.json')]
    validation = {'runs': len(validations), 'all_workload_checks_passed': bool(validations) and all((all(x.values()) for x in validations)), 'all_stage_counts_513': all((x['stage_metric_count_valid'] for x in rows)), 'measured_requests_completed': sum((x['completed'] for x in rows)), 'metrics_sampling_errors': sum((x['sample_errors'] for x in rows))}
    _artifacts.write_text(args.run_dir / 'validation.json', json.dumps(validation, indent=2))
    _artifacts.write_text(args.run_dir / 'kv-capacity.json', json.dumps(capacities, indent=2))
    a = [x for x in rows if x['phase'] in ('A_before', 'A_after') and x['rate'] == 16]
    b = [x for x in rows if x['phase'] == 'B_more_kv' and x['rate'] == 16]
    restoration = [x for x in rows if x['phase'] == 'A_after' and x['rate'] == 16]
    clean_rates = [rate for rate in sorted({x['rate'] for x in rows if x['phase'] == 'A_before'}) if all((x['preemptions'] == 0 and x['max_waiting'] == 0 for x in rows if x['phase'] == 'A_before' and x['rate'] == rate))]
    affected_rates = [rate for rate in sorted({x['rate'] for x in rows if x['phase'] == 'A_before'}) if all((x['preemptions'] > 0 for x in rows if x['phase'] == 'A_before' and x['rate'] == rate))]
    interval = None
    if clean_rates and affected_rates:
        high = min(affected_rates)
        lower = [x for x in clean_rates if x < high]
        if lower:
            interval = [max(lower), high]
    effect = {'refined_interval_req_s': interval, 'baseline_runs_at_16': len(a), 'expanded_kv_runs_at_16': len(b), 'restoration_observed': bool(restoration), 'hypothesis_supported': False}
    if a and b and restoration:
        effect['hypothesis_supported'] = all((x['preemptions'] > 0 for x in a)) and all((x['preemptions'] == 0 for x in b)) and (max((x['p95_ttft_ms'] for x in b)) < min((x['p95_ttft_ms'] for x in a)))
        for key in ('output_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms'):
            aa, bb = (statistics.mean((x[key] for x in a)), statistics.mean((x[key] for x in b)))
            effect[key] = {'baseline_mean': aa, 'expanded_kv_mean': bb, 'relative_change': bb / aa - 1}
    _artifacts.write_text(args.run_dir / 'intervention.json', json.dumps(effect, indent=2))
    lines = ['# 瓶颈验证实验结果', '', '三阶段只改变 vLLM 显存预算；表中为各轮对应指标的均值，p95 的均值不是合并请求的 p95。', '', '| 阶段 | 预算 | req/s | 轮数 | 输出 token/s | TTFT p95 ms | TPOT p95 ms | E2EL p95 ms | 抢占/轮 | KV 峰值均值 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in aggregates:
        lines.append(f"| {x['phase']} | {x['memory_budget']:.1f} | {x['rate']} | {x['repeats']} | {x['output_throughput']:.1f} | {x['p95_ttft_ms']:.1f} | {x['p95_tpot_ms']:.2f} | {x['p95_e2el_ms']:.0f} | {x['preemptions']:.1f} | {x['max_kv_usage']:.1%} |")
    lines += ['', '## 服务端阶段均值', '', '每轮前后快照差值覆盖客户端初始测试加正式 512 条请求；实际 count 见原始 CSV。首次排队、prefill、decode 均为该版本的时间区间定义；decode 包含期间的抢占等待，不能理解为纯 GPU 计算耗时。', '', '| 阶段 | req/s | 首次排队 ms | Prefill ms | Decode ms | 服务进程 CPU 核数均值 |', '|---|---:|---:|---:|---:|---:|']
    for x in aggregates:

        def fmt(key):
            value = x[key]
            return f'{value:.2f}' if value is not None else 'NA'
        lines.append(f"| {x['phase']} | {x['rate']} | {fmt('request_queue_time_seconds_mean_ms')} | {fmt('request_prefill_time_seconds_mean_ms')} | {fmt('request_decode_time_seconds_mean_ms')} | {x['server_cpu_cores_mean']:.2f} |")
    lines += ['', 'KV 容量：`' + json.dumps(capacities) + '`', '', '校验：`' + json.dumps(validation) + '`', '', '本实验能检验 KV 容量/抢占假设；没有采集 GPU SM、DRAM 带宽、指令或缓存硬件计数器，不能进一步宣称纯算力受限或显存带宽受限。CPU 核数只统计采样可见的自身服务进程，不能单凭平均值排除 CPU 关键路径瓶颈。']
    if interval:
        lines += ['', f'原配置下重复观测到的变化区间为 ({interval[0]}, {interval[1]}] req/s；该区间内的精确阈值未进一步测定。']
    if effect['hypothesis_supported']:
        lines += ['', '## 干预验证结论', '', '原预算与恢复预算的 16 req/s 运行均发生抢占；扩大 KV 预算的全部运行均未抢占，且各轮 TTFT p95 均低于全部原预算运行。前后对照支持“当前 KV 池容量不足触发排队与重算，是首 token 延迟突变的主要原因”。', '', '对照变化（合并前后 A 各轮统计量取均值，与 B 各轮统计量均值比较，不合并请求分位数）：']
        for key in ('output_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms'):
            value = effect[key]
            lines.append(f"- {key}: {value['baseline_mean']:.2f} → {value['expanded_kv_mean']:.2f}，相对变化 {value['relative_change']:+.1%}。")
        lines += ['', 'Decode 的绝对耗时仍占主要部分；消除抢占没有消除高并发生成开销，后续应另行定位 GPU kernel、带宽或 CPU 发射路径。不得将整个 decode 时间都归因于 KV 容量不足。']
    _artifacts.write_text(args.run_dir / 'RESULTS.md', '\n'.join(lines) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(args.run_dir) / '.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = [x for x in aggregates if x['rate'] == 16]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key, label in zip(axes, ['p95_ttft_ms', 'p95_tpot_ms', 'preemptions'], ['TTFT p95 (ms)', 'TPOT p95 (ms)', 'Preemptions / run']):
        ax.bar([x['phase'] for x in selected], [x[key] for x in selected], color=['tab:blue', 'tab:green', 'tab:blue'][:len(selected)])
        ax.set_ylabel(label)
        ax.tick_params(axis='x', labelrotation=15)
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('16 req/s: 0.8 -> 0.9 -> 0.8 process memory budget')
    fig.tight_layout()
    fig.savefig(_artifacts.output_file(args.run_dir / 'aba-evidence.png'), dpi=180)
    plt.close(fig)
    print('\n'.join(lines))
if __name__ == '__main__':
    main()
