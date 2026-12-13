"""Combine independent runs into a reproducible diagnostic evidence figure."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import json
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('controlled', type=Path)
    parser.add_argument('mixed', type=Path)
    args = parser.parse_args()
    out = args.controlled
    traces = sorted(json.loads(_artifacts.read_text(out / 'trace-summary.json')), key=lambda x: x['batch'])
    traces += json.loads(_artifacts.read_text(args.mixed / 'trace-summary.json'))
    model = json.loads(_artifacts.read_text(out / 'model-config.json'))
    calibration = json.loads(_artifacts.read_text(out / 'calibration.json'))
    hidden, intermediate = (model['hidden_size'], model['intermediate_size'])
    head_size = hidden // model['num_attention_heads']
    layer_params = hidden * (hidden + 2 * model['num_key_value_heads'] * head_size) + hidden ** 2 + 3 * hidden * intermediate
    linear_bytes = 2 * (model['num_hidden_layers'] * layer_params + hidden * model['vocab_size'])
    bandwidth = calibration['device_copy']['read_plus_write_GB_s']
    traffic = {'linear_weight_bytes_estimate': linear_bytes, 'linear_weight_GiB_estimate': linear_bytes / 1024 ** 3, 'copy_bandwidth_GB_s': bandwidth, 'weight_stream_reference_ms': linear_bytes / 1000000000.0 / bandwidth * 1000, 'assumptions': 'bf16 dense linear weights read once per step; exclude full input embedding, KV traffic, caching and extra traffic; calibration reference, not hardware-counter proof'}
    _artifacts.write_text(out / 'weight-traffic-model.json', json.dumps(traffic, indent=2) + '\n')
    mixed = json.loads(_artifacts.read_text(args.mixed / 'profile-mixed16.json'))
    perf = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(out, 'performance-batch-*.json')]
    profiles = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(out, 'profile-batch-*.json')]
    summary = {'controlled_run': str(out.resolve()), 'mixed_run': str(args.mixed.resolve()), 'performance_runs': len(perf), 'performance_requests': sum((len(x['requests']) for x in perf)), 'pure_decode_profiles': len(profiles), 'all_pure_decode_windows_valid': all((x['pure_decode_capture'] for x in profiles)), 'all_controlled_runs_valid': all((x['validated'] for x in perf + profiles)), 'mixed_requests_completed': mixed['completed'], 'mixed_capture_valid': mixed['validated'], 'all_runs_without_preemption': all((x['preemptions'] == 0 for x in perf + profiles + [mixed])), 'weight_traffic_model': traffic, 'trace_summaries': traces}
    _artifacts.write_text(out / 'comparison.json', json.dumps(summary, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(out) / '.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [f"Batch {x['batch']}" if isinstance(x['batch'], int) else 'ShareGPT 16 req/s' for x in traces]
    bottom = [0.0] * len(traces)
    for name in ['GEMM/GEMV', 'Attention', 'KV cache management', 'Elementwise/norm/activation', 'Other']:
        values = [100 * x['category_shares'].get(name, 0) for x in traces]
        axes[0].bar(labels, values, bottom=bottom, label=name)
        bottom = [a + b for a, b in zip(bottom, values)]
    axes[0].set(ylabel='GPU kernel duration share (%)')
    axes[0].legend(fontsize=7, loc='lower left')
    axes[1].bar(labels, [100 * x['kernel_busy_fraction'] for x in traces], color='tab:blue')
    axes[1].set(ylabel='Kernel interval union / kernel span (%)', ylim=(0, 100))
    for ax in axes:
        ax.tick_params(axis='x', labelrotation=18)
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Short GPU traces: controlled decode and original mixed workload')
    fig.tight_layout()
    fig.savefig(_artifacts.output_file(out / 'decode-evidence.png'), dpi=180)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('trace_summaries',)}, indent=2))
if __name__ == '__main__':
    main()
