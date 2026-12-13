"""Analyze independent timings and GPU interval unions from Kineto traces."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import gzip
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

def union_length(intervals):
    total = 0.0
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    total = sum((end - start for start, end in merged))
    return (total, merged)

def category(name):
    n = name.lower()
    if any((x in n for x in ('reshape_and_cache', 'copy_blocks', 'swap_blocks'))):
        return 'KV cache management'
    if any((x in n for x in ('flash', 'attention', 'splitkv'))):
        return 'Attention'
    if any((x in n for x in ('gemm', 'gemv', 'cutlass', 'xmma', 'cublas', 'marlin'))):
        return 'GEMM/GEMV'
    if any((x in n for x in ('fp8_quant', 'quantize'))):
        return 'Activation quantization'
    if any((x in n for x in ('norm', 'rotary', 'silu', 'activation', 'elementwise', 'vectorized'))):
        return 'Elementwise/norm/activation'
    return 'Other'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    perf = []
    for path in sorted(_artifacts.glob_files(args.run_dir, 'performance-batch-*.json')):
        d = json.loads(_artifacts.read_text(path))
        perf.append({'batch': d['batch'], 'file': path.name, 'validated': d['validated'], 'output_token_throughput': d['output_token_throughput'], 'mean_tpot_ms': statistics.mean((x['tpot_s'] for x in d['requests'])) * 1000, 'mean_ttft_ms': statistics.mean((x['ttft_s'] for x in d['requests'])) * 1000})
    if perf:
        with _artifacts.open_file(args.run_dir / 'performance.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(perf[0]))
            writer.writeheader()
            writer.writerows(perf)
    traces = []
    for path in sorted(_artifacts.rglob_files(args.run_dir / 'traces', '*.json.gz')):
        with gzip.open(_artifacts.artifact_file(path), 'rt') as f:
            trace = json.load(f)
        events = trace['traceEvents']
        kernels = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'kernel' and (e.get('dur', 0) > 0)]
        if not kernels:
            continue
        begin = min((e['ts'] for e in kernels))
        end = max((e['ts'] + e['dur'] for e in kernels))
        busy, merged = union_length([(e['ts'], e['ts'] + e['dur']) for e in kernels])
        names = defaultdict(lambda: {'count': 0, 'duration_us': 0.0})
        groups = Counter()
        for event in kernels:
            names[event['name']]['count'] += 1
            names[event['name']]['duration_us'] += event['dur']
            groups[category(event['name'])] += event['dur']
        total = sum(groups.values())
        batch_label = path.parent.name.removeprefix('batch-')
        batch = int(batch_label) if batch_label.isdigit() else batch_label
        with _artifacts.open_file(args.run_dir / f'kernels-batch-{batch}.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['kernel', 'category', 'count', 'duration_ms', 'share'])
            writer.writeheader()
            for name, value in sorted(names.items(), key=lambda x: x[1]['duration_us'], reverse=True):
                writer.writerow({'kernel': name, 'category': category(name), 'count': value['count'], 'duration_ms': value['duration_us'] / 1000, 'share': value['duration_us'] / total})
        gaps = [merged[i][0] - merged[i - 1][1] for i in range(1, len(merged))]
        runtime = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'cuda_runtime']
        row = {'batch': batch, 'trace': str(path.relative_to(args.run_dir)), 'kernel_count': len(kernels), 'kernel_span_ms': (end - begin) / 1000, 'kernel_busy_fraction': busy / (end - begin), 'max_gap_ms': max(gaps, default=0) / 1000, 'gap_over_100us_total_ms': sum((x for x in gaps if x > 100)) / 1000, 'cuda_graph_launches': sum(('cudaGraphLaunch' in e['name'] for e in runtime)), 'category_shares': {key: value / total for key, value in groups.items()}, 'top_kernels': [{'name': name, 'duration_ms': value['duration_us'] / 1000, 'count': value['count']} for name, value in sorted(names.items(), key=lambda x: x[1]['duration_us'], reverse=True)[:8]]}
        traces.append(row)
    _artifacts.write_text(args.run_dir / 'trace-summary.json', json.dumps(traces, indent=2))
    lines = ['# Decode 定位结果', '']
    if perf:
        lines += ['性能表只使用未启动 profiler 的独立运行，每档两轮。受控同长请求与原 ShareGPT 混合负载不直接计算优化收益。', '', '| 并发批量 | 轮数 | 输出 token/s | 请求平均 TPOT ms | 请求平均 TTFT ms |', '|---:|---:|---:|---:|---:|']
    else:
        lines += ['此目录仅保存混合负载诊断采样；请求延迟包含 profiler 和 trace 导出开销，不作为性能结果。', '']
    for batch in sorted({x['batch'] for x in perf}):
        group = [x for x in perf if x['batch'] == batch]
        lines.append(f"| {batch} | {len(group)} | {statistics.mean((x['output_token_throughput'] for x in group)):.1f} | {statistics.mean((x['mean_tpot_ms'] for x in group)):.2f} | {statistics.mean((x['mean_ttft_ms'] for x in group)):.2f} |")
    lines += ['', '## GPU 时间线', '', '忙碌比例是首个到最后一个 GPU kernel 之间的 kernel 区间并集占比，不是硬件 SM 利用率；类别比例是 kernel 时长总和占比，重叠时段没有去重。CUDA Graph 中 CPU aten 事件无法代表全部 GPU 运算。', '', '| 批量 | GPU kernel span ms | Kernel 忙碌比例 | GEMM/GEMV 时间占比 | Attention 时间占比 | 最大 kernel 间隙 ms |', '|---:|---:|---:|---:|---:|---:|']
    for x in traces:
        lines.append(f"| {x['batch']} | {x['kernel_span_ms']:.1f} | {x['kernel_busy_fraction']:.1%} | {x['category_shares'].get('GEMM/GEMV', 0):.1%} | {x['category_shares'].get('Attention', 0):.1%} | {x['max_gap_ms']:.3f} |")
    calibration = args.run_dir / 'calibration.json'
    if _artifacts.exists(calibration):
        d = json.loads(_artifacts.read_text(calibration))
        lines += ['', '## 本机微基准校准', '', f"设备拷贝有效读写带宽：{d['device_copy']['read_plus_write_GB_s']:.1f} GB/s。", '', '| GEMM | M | K | N | 中位耗时 ms | TFLOP/s | FLOP/byte 模型值 |', '|---|---:|---:|---:|---:|---:|---:|']
        for x in d['gemm']:
            lines.append(f"| {x['name']} | {x['batch']} | {x['k']} | {x['n']} | {x['median_ms']:.3f} | {x['TFLOP_s']:.1f} | {x['arithmetic_intensity']:.1f} |")
    lines += ['', '局限：未采集 SM/DRAM 硬件计数器；高 GPU 忙碌比例和 GEMM 耗时主导不能单独证明纯算力受限。低批量 GEMM 算术强度较低，权重搬运和并行度是候选原因；微基准缓存与整模型不同，不能把估计有效权重带宽当作实际 DRAM 带宽。']
    _artifacts.write_text(args.run_dir / 'RESULTS.md', '\n'.join(lines) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(args.run_dir) / '.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if perf:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        batches = sorted({x['batch'] for x in perf})
        for ax, key, label in zip(axes[:2], ['output_token_throughput', 'mean_tpot_ms'], ['Output throughput (token/s)', 'Mean request TPOT (ms)']):
            means = [statistics.mean((x[key] for x in perf if x['batch'] == b)) for b in batches]
            stds = [statistics.stdev((x[key] for x in perf if x['batch'] == b)) for b in batches]
            ax.errorbar(batches, means, yerr=stds, marker='o', capsize=4)
            ax.set(xlabel='Concurrent requests', ylabel=label)
            ax.grid(alpha=0.25)
        numeric = sorted([x for x in traces if isinstance(x['batch'], int)], key=lambda x: x['batch'])
        bottom = [0.0] * len(numeric)
        for name in ['GEMM/GEMV', 'Attention', 'KV cache management', 'Elementwise/norm/activation', 'Other']:
            values = [100 * x['category_shares'].get(name, 0) for x in numeric]
            axes[2].bar([str(x['batch']) for x in numeric], values, bottom=bottom, label=name)
            bottom = [a + b for a, b in zip(bottom, values)]
        axes[2].set(xlabel='Profile batch', ylabel='GPU kernel time share (%)')
        axes[2].legend(fontsize=7)
        fig.suptitle('Independent timing repeats and short decode profiles')
        fig.tight_layout()
        fig.savefig(_artifacts.output_file(args.run_dir / 'decode-summary.png'), dpi=180)
        plt.close(fig)
    print('\n'.join(lines))
if __name__ == '__main__':
    main()
