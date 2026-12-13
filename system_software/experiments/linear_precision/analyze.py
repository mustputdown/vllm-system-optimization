from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import csv
import json
import os
import statistics
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    run = parser.parse_args().run_dir
    rows = json.loads(_artifacts.read_text(run / 'progress.json'))
    new_rows = list(rows)
    plan = json.loads(_artifacts.read_text(run / 'plan.json'))
    reference = Path(plan['reference_run']) if plan.get('reference_run') else None
    if reference:
        assert json.loads(_artifacts.read_text(reference / 'status.json'))['status'] == 'completed'
        old_env = json.loads(_artifacts.read_text(reference / 'environment.json'))
        new_env = json.loads(_artifacts.read_text(run / 'environment.json'))
        assert old_env['gpu'] == new_env['gpu'] and old_env['dataset_sha256'] == new_env['dataset_sha256']
        for x in rows:
            x['reference_run'] = ''
        prior = []
        for x in json.loads(_artifacts.read_text(reference / 'progress.json')):
            if x['phase'] == 'baseline_after':
                x = dict(x)
                x['phase'] = 'baseline_reference_before'
                x['reference_run'] = str(reference)
                prior.append(x)
        rows = prior + rows
    metrics = ['output_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms', 'preemptions']
    groups = []
    for phase in dict.fromkeys((x['phase'] for x in rows)):
        values = [x for x in rows if x['phase'] == phase]
        group = {'phase': phase, 'token_budget': values[0]['token_budget'], 'repeats': len(values)}
        for key in metrics:
            group[key] = statistics.mean((x[key] for x in values))
            group[key + '_std'] = statistics.stdev((x[key] for x in values)) if len(values) > 1 else None
        groups.append(group)
    restored = any((x['phase'] == 'baseline_after' for x in rows))
    for name, values in [('summary.csv', rows), ('aggregate.csv', groups)]:
        with _artifacts.open_file(run / name, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    _artifacts.write_text(run / 'aggregate.json', json.dumps(groups, indent=2))
    a = [x for x in rows if x['phase'].startswith('baseline_')]
    baseline = {key: statistics.mean((x[key] for x in a)) for key in metrics}
    comparisons = []
    for x in groups:
        if not x['phase'].startswith('baseline_'):
            comparisons.append({'phase': x['phase'], 'token_budget': x['token_budget'], 'relative_change': {key: x[key] / baseline[key] - 1 for key in metrics if key != 'preemptions'}})
    _artifacts.write_text(run / 'comparison.json', json.dumps({'restoration_measured': restored, 'baseline_mean': baseline, 'candidates': comparisons}, indent=2))
    checks = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(run, '*/rate-*.validation.json')]
    validation = {'runs': len(checks), 'new_completed_requests': sum((x['completed'] for x in new_rows)), 'reference_rows': len(rows) - len(new_rows), 'completed_requests_in_comparison': sum((x['completed'] for x in rows)), 'all_length_checks_passed': bool(checks) and all((all(x.values()) for x in checks)), 'all_stage_counts_valid': all((x['stage_metric_count_valid'] for x in rows)), 'preemptions': sum((x['preemptions'] for x in rows)), 'sampling_errors': sum((x['sample_errors'] for x in rows))}
    _artifacts.write_text(run / 'validation.json', json.dumps(validation, indent=2))
    lines = ['# 系统软件线性精度对照结果', '', '各列为每轮对应统计量均值，p95不是合并请求后的p95；baseline_reference_before若存在来自显式记录的前次同卡恢复基线，未伪装成新测量。', '', '| 阶段 | Token预算 | 轮数 | 输出 token/s | TTFT p95 ms | TPOT p95 ms | E2EL p95 ms | 抢占/轮 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in groups:
        lines.append(f"| {x['phase']} | {x['token_budget']} | {x['repeats']} | {x['output_throughput']:.1f} | {x['p95_ttft_ms']:.1f} | {x['p95_tpot_ms']:.2f} | {x['p95_e2el_ms']:.0f} | {x['preemptions']:.1f} |")
    lines += ['', '相对前后基线合并均值的变化：' if restored else '恢复基线尚未测量；以下仅相对此次启动前基线，实验未完成，不能作为最终优化结论：']
    for x in comparisons:
        lines += ['', str(x['token_budget']) + ': ' + ', '.join((f'{k} {v:+.1%}' for k, v in x['relative_change'].items()))]
    lines += ['', '校验：`' + json.dumps(validation) + '`', '', '无业务SLO时保留多指标权衡；小幅差异需结合前后基线漂移和重复间标准差解释。Profiler未启用，结果只适用于此固定负载与配置。']
    quality_paths = [reference / 'baseline_before/quality.json', run / 'weight_only/quality.json'] if reference else [run / 'baseline_before/quality.json', run / 'fp8_candidate/quality.json']
    if all((_artifacts.exists(p) for p in quality_paths)):
        import numpy as np
        aa, bb = [json.loads(_artifacts.read_text(p)) for p in quality_paths]
        delta = np.array([int(b['correct']) - int(a['correct']) for a, b in zip(aa['requests'], bb['requests'])])
        assert len(delta) == 1319
        rng = np.random.default_rng(20261209)
        bootstrap = np.array([rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(10000)])
        q = {'baseline_accuracy': aa['accuracy'], 'fp8_accuracy': bb['accuracy'], 'paired_delta': float(delta.mean()), 'paired_bootstrap_95': np.quantile(bootstrap, [0.025, 0.975]).tolist(), 'baseline_format_failures': aa['format_failures'], 'fp8_format_failures': bb['format_failures'], 'baseline_length_finishes': aa['length_finishes'], 'fp8_length_finishes': bb['length_finishes'], 'gsm8k_baseline_token_throughput': aa['output_token_throughput'], 'gsm8k_fp8_token_throughput': bb['output_token_throughput']}
        _artifacts.write_text(run / 'quality-comparison.json', json.dumps(q, indent=2))
        lines += ['', '完整GSM8K配对质量结果：`' + json.dumps(q) + '`', '', '精度容忍度未由用户定义，不自动采用FP8作为默认精度；区间仅反映本测试集题目重采样。']
    _artifacts.write_text(run / 'RESULTS.md', '\n'.join(lines) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(run) / '.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(axes, metrics[:3], ['Output token/s', 'TTFT p95 (ms)', 'TPOT p95 (ms)']):
        ax.bar([x['phase'] for x in groups], [x[key] for x in groups], yerr=[x[key + '_std'] or 0 for x in groups], capsize=4)
        ax.set_ylabel(label)
        ax.tick_params(axis='x', labelrotation=25)
        ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(_artifacts.output_file(run / 'scheduler-comparison.png'), dpi=180)
    plt.close(fig)
    print('\n'.join(lines))
if __name__ == '__main__':
    main()
