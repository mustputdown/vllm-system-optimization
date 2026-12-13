"""Finalize measured development + disjoint holdout without changing routing."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.service_analysis import audit_service
import hashlib, json, re, shutil, statistics, subprocess, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
run = Path(sys.argv[1]).resolve()
holdout = Path(json.loads(_artifacts.read_text(run / 'holdout.json'))['path'])
assert json.loads(_artifacts.read_text(holdout / 'status.json'))['status'] == 'completed'
subprocess.run([sys.executable, str(ROOT / 'application/experiments/pairdot/summarize.py'), str(run)], check=True)
audit_service(holdout)
out = _artifacts.analysis_directory(run)
data = json.loads(_artifacts.read_text(out / 'summary.json'))
audit = json.loads(_artifacts.read_text(holdout / 'audit.json'))
assert audit['all_fixed_work'] and audit['all_zero_preemptions'] and audit['no_observed_foreign_gpu_processes']
rows = json.loads(_artifacts.read_text(holdout / 'progress.json'))
comparisons = []
for name in json.loads(_artifacts.read_text(holdout / 'plan.json'))['workloads']:
    a = [r for r in rows if r['workload'] == name and r['phase'].startswith('baseline_')]
    b = [r for r in rows if r['workload'] == name and r['phase'] == 'combined']
    keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
    base = {k: statistics.mean((r[k] for r in a)) for k in keys}
    candidate = {k: statistics.mean((r[k] for r in b)) for k in keys}
    comparisons.append({'workload': name, 'baseline': base, 'candidate': candidate, 'relative': {k: candidate[k] / base[k] - 1 for k in keys}, 'all_candidates_above_all_controls': min((r[keys[0]] for r in b)) > max((r[keys[0]] for r in a)), 'raw_candidate_tps': [r[keys[0]] for r in b], 'raw_control_tps': [r[keys[0]] for r in a]})
manifest = json.loads(_artifacts.read_text(holdout / 'workload-manifest.json'))
route_sha = hashlib.sha256(_artifacts.read_bytes(run / 'source_bf16_pairdot/routing.json')).hexdigest()
assert manifest['routing_sha256_before_selection'] == route_sha
assert _artifacts.read_bytes(run / 'source_bf16_pairdot/routing.json') == _artifacts.read_bytes(holdout / 'source_bf16_pairdot/routing.json')
compiler = {}
expected_configs = len(set((tuple(v) for v in json.loads(_artifacts.read_text(run / 'source_bf16_pairdot/routing.json'))['points'].values())))
for label, folder in [('pairdot_only', run / 'pairdot_only'), ('combined', run / 'combined'), ('heldout_combined', holdout / 'combined')]:
    text = _artifacts.read_text(folder / 'server.log')
    paths = re.findall('Using cache directory: (\\S+)/backbone', text)
    cache = Path(paths[-1]) / 'triton_cache'
    variants = []
    if label != 'pairdot_only':
        graph_files = []
        for graph in _artifacts.glob_files(Path(paths[-1]) / 'inductor_cache', '*/*.py'):
            code = _artifacts.read_text(graph)
            if 'torch.ops.vllm.project_pairdot_swiglu' in code and 'torch.ops.vllm.project_bf16_linear' in code:
                graph_files.append(str(graph))
        assert graph_files, 'Combined graph must contain both operators'
    perf = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(folder, '*-rep*.json')]
    for p in _artifacts.glob_files(cache, '*/pairdot_swiglu.ttir'):
        t = _artifacts.read_text(p)
        stamp = _artifacts.stat(p).st_mtime
        variants.append({'file': str(p), 'runtime_m': '%arg3: i32' in t, 'mtime': stamp, 'created_in_performance': any((d['window_start'] <= stamp <= d['window_end'] for d in perf))})
    compiler[label] = {'variant_count': len(variants), 'created_in_performance': sum((v['created_in_performance'] for v in variants)), 'variants': variants}
    if label != 'pairdot_only':
        compiler[label]['both_ops_compiled_graphs'] = graph_files
    assert len(variants) == expected_configs and all((v['runtime_m'] for v in variants)), compiler[label]
    assert not compiler[label]['created_in_performance']
    proof = run / 'compiler-proof' / label
    _artifacts.mkdir(proof, parents=True, exist_ok=True)
    archived = []
    for i, v in enumerate(variants):
        for suffix in ['.ttir', '.json', '.ptx']:
            source = Path(v['file']).with_suffix(suffix)
            if _artifacts.exists(source):
                dest = proof / f'config-{i}{suffix}'
                _artifacts.copy2(source, dest)
                archived.append(str(dest))
    if label != 'pairdot_only':
        _artifacts.copy2(graph_files[0], proof / 'compiled-graph.py')
    compiler[label]['archived_files'] = archived
checks = {'formal_development_windows': data['audit']['runs'], 'formal_development_requests': data['audit']['completed_requests'], 'heldout_windows': audit['runs'], 'heldout_requests': audit['completed_requests'], 'gsm8k_question_evaluations': 3957, 'total_performance_windows': data['audit']['runs'] + audit['runs'], 'total_performance_requests': data['audit']['completed_requests'] + audit['completed_requests'], 'fixed_work': True, 'zero_preemptions': True, 'no_observed_foreign_gpu_processes': True, 'heldout_ids_and_prompt_disjoint': manifest['development_ids_disjoint'] and manifest['development_prompt_text_disjoint'], 'routing_frozen_before_holdout_selection': True, 'no_live_pairdot_compilation': True, 'default_enabled': False, 'strict_all_task_accuracy_equivalence_proven': False}
for directory in ['source_bf16_pairdot', 'source_bf16_gemm']:
    meta = json.loads(_artifacts.read_text(ROOT / 'application/experiments' / directory / 'source-manifest.json'))
    unchanged = hashlib.sha256(_artifacts.read_bytes(Path(meta['source']))).hexdigest() == meta['baseline_sha256']
    assert unchanged
    checks[directory + '_installed_source_unchanged'] = unchanged
for meta in json.loads(_artifacts.read_text(ROOT / 'application/experiments/matrix_census/source-manifest.json')):
    assert hashlib.sha256(_artifacts.read_bytes(Path(meta['source']))).hexdigest() == meta['baseline_sha256']
checks['installed_worker_and_runner_unchanged'] = True
for key in ['sched_schedstats', 'perf_event_paranoid']:
    checks[key] = _artifacts.read_text(Path('/proc/sys/kernel') / key).strip()
data.update(heldout={'run': str(holdout), 'comparisons': comparisons, 'audit': audit, 'manifest': manifest}, compiler=compiler, final_checks=checks)
data['development_gpu'] = json.loads(_artifacts.read_text(run / 'environment.json'))['gpu']
data['heldout_gpu'] = json.loads(_artifacts.read_text(holdout / 'environment.json'))['gpu']
if _artifacts.exists(run / 'holdout-retry.json'):
    data['excluded_holdout_attempt'] = json.loads(_artifacts.read_text(run / 'holdout-retry.json'))
_artifacts.write_text(out / 'summary.json', json.dumps(data, indent=2))
_artifacts.write_text(out / 'final-checks.json', json.dumps(checks, indent=2))
lines = ['# 真实矩阵覆盖到源码优化：结果索引', '', '先用完整混合负载定位时间加权覆盖，再扩大成对gate/up的融合范围；保持原权重布局、BF16投影舍入、固定请求工作量，所有矩阵配置在warmup完成编译。', '', '[完整归因报告](../../matrix_coverage/20261211T050643Z/REPORT.md) · [开发消融及质量报告](REPORT.md) · [机器汇总](summary.json) · [最终检查](final-checks.json)', '', '## 组合方案相对前后原版的端到端结果', '', '|数据组|负载|吞吐变化|TPOT p95变化|E2E p95变化|', '|---|---|---:|---:|---:|']
for r in [r for r in data['comparisons'] if r['phase'] == 'combined']:
    d = r['relative']
    lines.append(f"|开发|{r['workload']}|{d['output_token_throughput']:+.2%}|{d['p95_tpot_ms']:+.2%}|{d['p95_e2e_ms']:+.2%}|")
for r in comparisons:
    d = r['relative']
    lines.append(f"|独立验证|{r['workload']}|{d['output_token_throughput']:+.2%}|{d['p95_tpot_ms']:+.2%}|{d['p95_e2e_ms']:+.2%}|")
lines += ['', f"预设开发主负载ShareGPT吞吐≥3%的性能门禁通过：{data['performance_gate_passed']}。没有更换主负载或事后用延迟收益替代吞吐门槛。默认关闭；改善范围按表报告。", '', '## 因果证据与三层工作', '', '应用层：Qwen2MLP.forward的同一dot计算成对gate/up列，并保留投影BF16舍入；M32..2048使用冻结近邻锚点，其他原路回退。', '', '系统软件层：实际Inductor激活语义、动态M不特化、9个配置全部warmup、cuBLASLt独立和组合消融；GPU回读CPU墙钟与kernel重叠约97.9%，不能把.tolist等待当作Python转换计算。全部正式pairdot配置在性能窗口内新建编译变体为0。', '', '微体系结构层：原版GEMM占kernel时间79.33%，up42.98%、down21.98%；旧M32/64融合只覆盖2.46%，新M32..2048范围覆盖原版约39.01%的kernel时间。计算/归约/矩阵角色通过真实执行器M和4个GPU标记归因，拆分归约附着主矩阵；shape计数与时间覆盖分开。未取得PMU，不宣称SM利用率或实际DRAM流量。', '', '无profiler形状普查与完整CUDA采样的精确M分布存在15%–17% TV差异，按M区间聚合约2.2%–2.4%；重加权支持集和未匹配样本数量在归因报告明确列出。诊断与正式性能不混算。', '', '## 数值、任务质量与泛化', '', '162组独立层/新M/输入尺度检查最大NRMSE0.0002813；18个未见形状的局部性能最差0.9979倍；fallback/图捕获/编译通过。数学上保持BF16投影舍入和FP32激活，并不等同完整模型文本位级一致。', '', '|GSM8K阶段|正确/1319|', '|---|---:|']
for phase in ['baseline_before', 'combined', 'baseline_after']:
    lines.append(f"|{phase}|{data['quality'][phase]['correct']}|")
q = data['quality_difference']
lo, hi = q['paired_question_bootstrap_95']
lines += ['', f"组合相对前后逐题均值差{q['delta_accuracy'] * 100:+.2f}个百分点，条件配对bootstrap95%区间[{lo * 100:+.2f},{hi * 100:+.2f}]；不覆盖全部运行波动，不证明所有任务精度不降。", '', '独立验证在routing冻结后选择，与开发集ID和首轮prompt文本均不重叠：128条12rps、另96条burst，输入/输出工作量及种子在manifest；测试后不再调配置。两组仍来自同一ShareGPT语料，不冒称跨模型/跨硬件验证。', '', '## 提交与复现', '', f"正式开发{checks['formal_development_windows']}窗口/{checks['formal_development_requests']}请求，独立验证{checks['heldout_windows']}窗口/{checks['heldout_requests']}请求，合计{checks['total_performance_windows']}窗口/{checks['total_performance_requests']}请求；GSM8K3957题次。诊断、预热和微基准另计。所有usage匹配、无抢占、未采样观测到同卡外部进程，CPU/GPU原始遥测、版本、配置、源码、算法表及中间结果均保留。", '', '现有Conda中执行`python tools/run_matrix_coverage_study.py --gpu 2`，或加--diagnostics-only仅复现归因。逐步脚本和前置条件见各层README。需要本地模型/数据和已分配空闲GPU，不新增AI/形式化求解器运行依赖。形式化规格、掩码/形状/回退/舍入等证明义务仅在报告中讨论。共享安装、OS配置、权重、GPU时钟未修改。', '', '![开发四方案消融](results.png)']
text = '\n'.join(lines) + '\n'
diagnostic = Path(data.get('study_context', {})['diagnostic'])
diag = json.loads(_artifacts.read_text(diagnostic / 'baseline/analysis.json'))
cov = diag['coverage']
text = text.replace('../../matrix_coverage/20261211T050643Z/REPORT.md', os.path.relpath(_artifacts.analysis_directory(diagnostic) / 'REPORT.md', out))
text = text.replace('9个配置', f'{expected_configs}个配置')
text = text.replace('79.33%', f"{diag['category_gpu_us']['GEMM/GEMV'] / cov['all_nonmarker_kernel_us']:.2%}")
text = text.replace('42.98%', f"{cov['gate_up_us'] / cov['all_nonmarker_kernel_us']:.2%}")
text = text.replace('21.98%', f"{sum((r['gpu_us'] for r in diag['shape_rows'] if r['role'] == 'down')) / cov['all_nonmarker_kernel_us']:.2%}")
text = text.replace('2.46%', f"{cov['fusion_fraction_of_all_kernels']:.2%}")
text = text.replace('39.01%', f"{sum((r['gpu_us'] for r in diag['shape_rows'] if r['role'] == 'gate_up' and 32 <= r['m'] <= 2048)) / cov['all_nonmarker_kernel_us']:.2%}")
text = text.replace('两组仍来自同一ShareGPT语料，不冒称跨模型/跨硬件验证。', f"开发在GPU{data['development_gpu']}、独立验证在GPU{data['heldout_gpu']}，各组都在同一物理卡内完成前后对照；两组仍来自同一ShareGPT语料和同型号RTX4090，不冒称跨模型/跨GPU架构验证。")
_artifacts.write_text(out / 'INDEX.md', text)
if data.get('reference'):
    with _artifacts.open_file(out / 'INDEX.md', 'a') as f:
        f.write('\n\n开发数据来源：首次运行的组合阶段因路径覆盖无效，原文保留并排除；报告只复用其24个正确完成窗口，再加入修正后的20个新窗口。reference.json与invalid-combined.json记录原因、阶段和来源，没有重复计数。未来一键脚本已修正路径优先级并在发请求前检查两种源码确已同时启用。\n')
if data.get('excluded_holdout_attempt'):
    with _artifacts.open_file(out / 'INDEX.md', 'a') as f:
        f.write('\n\n独立验证首次在GPU2启动时检测到外部PID3841213，自动停止自己的进程，未完成数据排除；随后在空闲GPU3完整重跑三阶段，未重新调路由。holdout-retry.json记录来源。复现本轮双卡安排可用--gpu 2 --holdout-gpu 3；仍串行执行。\n')
print(out / 'INDEX.md')
