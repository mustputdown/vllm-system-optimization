"""Rebuild the complete report and verify source/data provenance, without a GPU run."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[3]
ref = Path(sys.argv[1]).resolve()
follow = json.loads(_artifacts.read_text(ref / 'followups.json'))
balanced = Path(follow['balanced_run'])
channel = Path(json.loads(_artifacts.read_text(ref / 'channel-followup.json'))['path'])
numa = Path(json.loads(_artifacts.read_text(channel / 'reference.json'))['path'])
gpu = json.loads(_artifacts.read_text(ref / 'environment.json'))['gpu']

def choose(folder, low, high, metadata):
    values = []
    for p in _artifacts.iter_files(folder):
        if not low <= p.name <= high or not _artifacts.exists(p / 'status.json') or (not _artifacts.exists(p / metadata)):
            continue
        d = json.loads(_artifacts.read_text(p / metadata))
        if str(d['gpu']) == str(gpu):
            values.append(p)
    assert len(values) == 1, values
    return values[0]
micro = choose(ROOT / 'microarchitecture/experiments/block_table_transfer/runs', _artifacts.run_directory(balanced).name, _artifacts.run_directory(numa).name, 'measurements.json')
quality = choose(ROOT / 'application/experiments/runtime_policies/runs/quality', _artifacts.run_directory(numa).name, _artifacts.run_directory(channel).name, 'plan.json')
out = _artifacts.analysis_directory(ref)
_artifacts.mkdir(out, parents=True, exist_ok=True)

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)
for folder in [ref, balanced, numa, channel]:
    owner = next(parent for parent in folder.parents if parent.parent.name == 'experiments')
    run(str((owner / 'analyze.py').relative_to(ROOT)), folder)
for folder in [ref, balanced]:
    run('application/experiments/runtime_policies/analyze_controller.py', folder)
run('application/experiments/runtime_policies/summarize.py', ref, numa, micro, quality, out, '--balanced', balanced)
run('system_software/experiments/source_channel_fp8/summarize.py', channel)
run('system_software/experiments/source_channel_fp8/plot.py', channel)
checks = {}
total_requests = 0
for folder in [ref, balanced, numa, channel]:
    assert json.loads(_artifacts.read_text(folder / 'status.json'))['status'] == 'completed'
    audit = json.loads(_artifacts.read_text(folder / 'audit.json'))
    checks[str(folder.relative_to(ROOT))] = {'fixed_work': audit['all_fixed_work'], 'no_observed_foreign_gpu_pids': audit['no_observed_foreign_gpu_processes'], 'zero_preemptions': audit['all_zero_preemptions']}
    assert all(checks[str(folder.relative_to(ROOT))].values())
    total_requests += audit['completed_requests']
source_checks = {}
for name in ['application/experiments/source_block_table', 'system_software/experiments/source_channel_fp8']:
    d = json.loads(_artifacts.read_text(ROOT / name / 'source-manifest.json'))
    source_checks[name] = hashlib.sha256(_artifacts.read_bytes(Path(d['source']))).hexdigest() == d['baseline_sha256']
assert all(source_checks.values())
question_evaluations = sum((json.loads(_artifacts.read_text(p))['n'] for folder in [quality, channel] for p in _artifacts.glob_files(folder, '*/gsm8k.json')))
assert question_evaluations == 6 * 1319
channel_summary = json.loads(_artifacts.read_text(channel / 'channel-summary.json'))
summary = json.loads(_artifacts.read_text(out / 'summary.json'))
summary.update(channel_source={'path': str(channel), 'data': channel_summary}, new_performance_requests=total_requests, new_quality_question_evaluations=question_evaluations)
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
final = {'formal_performance_windows': sum((len(json.loads(_artifacts.read_text(p / 'progress.json'))) for p in [ref, balanced, numa, channel])), 'new_performance_requests': total_requests, 'new_quality_question_evaluations': question_evaluations, 'source_unchanged': source_checks, 'audits': checks, 'excluded_pilot': str(ROOT / 'application/experiments/runtime_policies/runs/20261210T165211Z'), 'hardware_pmu_available': False, 'kernel_schedstat_wait_enabled': False, 'note': 'Formalized invariants in report; these are experimental checks, not a machine-checked whole-system proof.'}
_artifacts.write_text(out / 'final-checks.json', json.dumps(final, indent=2))
with _artifacts.open_file(out / 'REPORT.md', 'a') as f:
    f.write('\n## 系统软件源码补充与总工作量\n\n')
    f.write(f"新增正式性能窗口{final['formal_performance_windows']}个，固定工作量请求{total_requests}条；独立质量题次{question_evaluations}。不含预热、profile、失败/排除先导组或复用的历史reference。\n\n")
    f.write('FP8逐通道源码完整结果：[' + str(_artifacts.run_directory(channel).name) + '](' + os.path.relpath(_artifacts.analysis_directory(channel) / 'channel-summary.json', out) + ')；原始分组/质量数据已并入summary.json。新源码与上游FP8 kernel的贡献分别讨论，未把上游速度归于逐通道补丁。\n')
print(json.dumps({k: v for k, v in final.items() if k not in ['audits']}, indent=2))
