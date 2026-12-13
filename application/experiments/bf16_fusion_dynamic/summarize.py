"""Compare the dynamic activation revision against its recorded controls."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common import artifacts
from common.provenance import source_check, source_hash_matches
from common.service_analysis import audit_service, compare_windows, paired_quality


def summarize(run):
    plan = json.loads(artifacts.read_text(run / 'plan.json'))
    if json.loads(artifacts.read_text(run / 'status.json'))['status'] != 'completed':
        raise ValueError('Dynamic service trial is incomplete')
    audit = audit_service(run)
    if not all(audit[k] for k in ('all_fixed_work', 'all_zero_preemptions', 'no_observed_foreign_gpu_processes')):
        raise ValueError('Dynamic service audit failed')
    rows = json.loads(artifacts.read_text(run / 'progress.json'))
    comparisons = compare_windows(rows, 'bf16_fusion', plan['workloads'])
    quality, difference = paired_quality(run, 'bf16_fusion', seed=20261215)
    if not artifacts.exists(run / 'compiler-variants.json'):
        script = Path(__file__).resolve().parents[3] / 'system_software/experiments/bf16_fusion/analyze.py'
        subprocess.run([sys.executable, str(script), str(run)], check=True)
    compiler = json.loads(artifacts.read_text(run / 'compiler-variants.json'))
    root = Path(__file__).resolve().parents[3]
    metadata = json.loads(artifacts.read_text(run / 'source_bf16_fusion/source-manifest.json'))
    import hashlib
    installed = source_check(run, 'installed_qwen_source_unchanged', lambda: hashlib.sha256(Path(metadata['source']).read_bytes()).hexdigest() == metadata['baseline_sha256'])
    frozen = source_check(run, 'kernel_frozen', lambda: source_hash_matches(run, root / 'application/experiments/source_bf16_gemm/fused_swiglu.py'))
    def activation_hash():
        if not source_hash_matches(run, root / 'application/experiments/source_bf16_fusion/dynamic_activation.py'):
            raise ValueError('Dynamic activation changed after measurement')
        return hashlib.sha256((root / 'application/experiments/source_bf16_fusion/dynamic_activation.py').read_bytes()).hexdigest()
    activation = source_check(run, 'dynamic_activation_sha256', activation_hash)
    if not installed or not frozen:
        raise ValueError('Dynamic source provenance failed')
    references = {p['name'] for p in plan['phases'] if p.get('reference_only')}
    primary = next(r for r in comparisons if r['workload'] == plan['acceptance']['primary'])
    summary = {'run': str(run.resolve()), 'comparison': comparisons, 'quality': quality,
               'quality_difference': difference, 'compiler_variants': compiler, 'audit': audit,
               'performance_gate_passed': primary['relative']['output_token_throughput'] >= plan['acceptance']['minimum_throughput_gain'] and all(r['relative']['output_token_throughput'] >= -plan['acceptance']['max_secondary_regression'] for r in comparisons),
               'default_enabled': False, 'strict_task_losslessness_proven': False,
               'installed_qwen_source_unchanged': installed, 'kernel_frozen': frozen, 'dynamic_activation_sha256': activation,
               'historical_reference': json.loads(artifacts.read_text(run / 'reference.json')) if artifacts.exists(run / 'reference.json') else None,
               'historical_performance_windows': sum(r['phase'] in references for r in rows),
               'new_performance_windows': sum(r['phase'] not in references for r in rows),
               'new_requests': sum(r['completed'] for r in rows if r['phase'] not in references),
               'new_quality_question_evaluations': 1319 * (3 - len(references)),
               'historical_quality_question_evaluations': 1319 * len(references)}
    artifacts.write_text(artifacts.analysis_directory(run) / 'summary.json', json.dumps(summary, indent=2) + '\n')
    lines = ['# 动态激活修正服务对照', '', '只改变回退激活的动态参数特化方式；比较本次候选与所记录前后原版。历史参照单独计数。', '', '|负载|吞吐变化|TPOT p95变化|前后漂移|', '|---|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"|{r['workload']}|{r['relative']['output_token_throughput']:+.2%}|{r['relative']['p95_tpot_ms']:+.2%}|{r['baseline_throughput_drift']:+.2%}|")
    lines += ['', f"正式性能窗口新增激活编译变体：{compiler['variants_created_during_performance']}。", '', '质量差与配对区间见 summary.json；统计区间不证明所有任务严格无损。']
    artifacts.write_text(artifacts.analysis_directory(run) / 'REPORT.md', '\n'.join(lines) + '\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    summarize(parser.parse_args().run)
