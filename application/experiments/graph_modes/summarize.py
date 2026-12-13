"""Independent system-software contribution and source-prototype rejection."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.service_analysis import audit_service
import hashlib, json, os, statistics, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
run = Path(sys.argv[1]).resolve()
assert json.loads(_artifacts.read_text(run / 'status.json'))['status'] == 'completed'
context = json.loads(_artifacts.read_text(run / 'study-context.json')) if _artifacts.exists(run / 'study-context.json') else {}
diag = Path(context['diagnostic'])
probe = Path(context['cache_probe'])
audit_service(run)
audit = json.loads(_artifacts.read_text(run / 'audit.json'))
assert audit['all_fixed_work'] and audit['all_zero_preemptions'] and audit['no_observed_foreign_gpu_processes']
rows = json.loads(_artifacts.read_text(run / 'progress.json'))
plan = json.loads(_artifacts.read_text(run / 'plan.json'))
cpu = json.loads(_artifacts.read_text(run / 'cpu-and-classes.json'))
comparisons = []
keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
for workload in plan['workloads']:
    controls = [r for r in rows if r['workload'] == workload and r['phase'].startswith('baseline_')]
    baseline = {k: statistics.mean((r[k] for r in controls)) for k in keys}
    base_cpu = statistics.mean((r['cpu_seconds'] for r in cpu if r['workload'] == workload and r['phase'].startswith('baseline_')))
    phases = {}
    for phase in ['original_full', 'optimized_piece', 'optimized_full']:
        rs = [r for r in rows if r['workload'] == workload and r['phase'] == phase]
        values = {k: statistics.mean((r[k] for r in rs)) for k in keys}
        cost = statistics.mean((r['cpu_seconds'] for r in cpu if r['workload'] == workload and r['phase'] == phase))
        phases[phase] = {**values, 'cpu_seconds': cost, 'raw_tps': [r[keys[0]] for r in rs]}
        comparisons.append({'workload': workload, 'comparison': phase + '_vs_original', 'reference': baseline, 'candidate': values, 'relative': {k: values[k] / baseline[k] - 1 for k in keys}, 'cpu_seconds_change': cost / base_cpu - 1, 'all_candidates_above_controls': min((r[keys[0]] for r in rs)) > max((r[keys[0]] for r in controls))})
    before, after = (phases['optimized_piece'], phases['optimized_full'])
    comparisons.append({'workload': workload, 'comparison': 'full_increment_on_optimized', 'reference': {k: before[k] for k in keys}, 'candidate': {k: after[k] for k in keys}, 'relative': {k: after[k] / before[k] - 1 for k in keys}, 'cpu_seconds_change': after['cpu_seconds'] / before['cpu_seconds'] - 1, 'all_candidates_above_controls': min(after['raw_tps']) > max(before['raw_tps'])})
quality = {p: json.loads(_artifacts.read_text(run / p / 'gsm8k.json')) for p in ['baseline_before', 'original_full', 'optimized_full', 'baseline_after']}
assert all((q['n'] == 1319 for q in quality.values()))
a, b = [np.array([r['correct'] for r in quality[p]['requests']], dtype=float) for p in ['baseline_before', 'baseline_after']]
qdiff = {}
rng = np.random.default_rng(20261219)
for phase in ['original_full', 'optimized_full']:
    c = np.array([r['correct'] for r in quality[phase]['requests']], dtype=float)
    diff = c - (a + b) / 2
    boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)]
    qdiff[phase] = {'delta_accuracy': float(diff.mean()), 'paired_question_bootstrap_95': np.percentile(boots, [2.5, 97.5]).tolist()}
diagnostic = json.loads(_artifacts.read_text(diag / 'runtime-summary.json'))
source_probe = json.loads(_artifacts.read_text(probe / 'results.json'))
installed = True
for meta in json.loads(_artifacts.read_text(ROOT / 'application/experiments/matrix_census/source-manifest.json')):
    installed &= hashlib.sha256(_artifacts.read_bytes(Path(meta['source']))).hexdigest() == meta['baseline_sha256']
installed &= hashlib.sha256(_artifacts.read_bytes(Path(source_probe['source']))).hexdigest() == source_probe['source_sha256']
assert installed
summary = {'run': str(run), 'diagnostic': str(diag), 'comparisons': comparisons, 'quality': {p: {k: q[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes']} for p, q in quality.items()}, 'quality_differences': qdiff, 'allocator_and_graph_diagnostic': diagnostic, 'cache_source_probe': source_probe, 'audit': audit, 'installed_worker_runner_graph_source_unchanged': installed, 'default_enabled': False, 'strict_all_task_accuracy_equivalence_proven': False, 'contribution_scope': 'Graph mode is upstream vLLM capability; cache __call__ source prototype was not deployed.'}
gates = {}
for comp in ['original_full_vs_original', 'full_increment_on_optimized', 'optimized_full_vs_original']:
    relevant = [r for r in comparisons if r['comparison'] == comp]
    primary = next((r for r in relevant if r['workload'] == plan['acceptance']['primary']))
    gain = primary['relative']['output_token_throughput']
    secondary = all((r['relative']['output_token_throughput'] >= -plan['acceptance']['max_secondary_regression'] for r in relevant if r['workload'] != plan['acceptance']['primary']))
    gates[comp] = {'primary_throughput_gain': gain, 'minimum_primary_gain': plan['acceptance']['minimum_throughput_gain'], 'primary_pass': gain >= plan['acceptance']['minimum_throughput_gain'], 'secondary_throughput_pass': secondary, 'performance_pass': gain >= plan['acceptance']['minimum_throughput_gain'] and secondary}
summary['performance_gates'] = gates
out = _artifacts.analysis_directory(run)
_artifacts.mkdir(out, parents=True, exist_ok=True)
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
lines = ['# 系统软件层：CUDA Graph粒度与运行时成本', '', '## 问题与可检验假设', '', '在原版与当前成对矩阵融合版中，分段CUDA Graph的图回放、Attention直接调用和临时张量创建会重复经过host路径。假设完整decode图能减少这些提交与缓存分配请求；是否构成端到端瓶颈必须用无profiler原版/优化版双对照验证。', '', 'FULL_AND_PIECEWISE是vLLM0.10.1已有能力：当前FA2后端只对支持的uniform decode完整捕获，混合prefill保持分段，不符合捕获范围则直接执行。本实验研究执行配置与测量证据，不声称发明新的CUDA Graph。应用层pairdot源码和权重保持冻结。', '', '## 四条件诊断', '', '|应用与图模式|实际FULL/PIECEWISE/NONE步数|FULL/PIECEWISE每步图提交|缓存分配请求|设备分配|', '|---|---|---|---:|---:|']
for phase, d in diagnostic.items():
    modes = d['actual_graph_modes']
    counts = '/'.join((str(modes.get(m, {}).get('steps', 0)) for m in ['FULL', 'PIECEWISE', 'NONE']))
    calls = '/'.join((f"{modes[m]['mean_graph_launches']:.1f}" if m in modes else '-' for m in ['FULL', 'PIECEWISE']))
    delta = d['allocator']['census']['delta']
    lines.append(f"|{phase}|{counts}|{calls}|{delta['allocation.all.allocated']}|{delta.get('num_device_alloc', '未提供')}|")
lines += ['', '分配请求来自PyTorch缓存分配器，不等于cudaMalloc。所有四条件在全负载期间设备分配/释放、OOM和重试增量为0。因此没有证据支持把驱动层内存申请作为本轮主瓶颈。FULL图把可用步骤的图提交29→1，并消除大量host分配请求。', '', '无profiler形状普查中，原版PIECEWISE模型提交墙钟约2.56ms/步，FULL约0.24ms/步；优化版PIECEWISE约2.65ms/步，FULL约0.16ms/步。两类步骤的形状/阶段分布不同，属于诊断统计，不作配对的纯CPU计算量结论。短CPU trace和GPU-only trace分开，排除gpu_user_annotation重复事件；CPU墙钟仍包含GPU等待。实际API调用数通过GPU标记的correlation与runtime/driver调用关联，优先统计runtime避免重复。', '', '## 源码候选及淘汰依据', '', '抽取当前CUDAGraphWrapper.__call__，对比末次descriptor/entry缓存快路径。隔离harness以stub replay测量Python分派，检查模式不匹配、形状变化、debug地址变化、冷捕获和回放转换。实际形状序列下每次调用约节省43ns，按29片估计仅0.0013ms/步，远小于GPU步骤成本。因此该源码原型未安装、未加入端到端试验，不把stub数值当作GPU收益。原型要求entry映射不被外部清空，不能声称生产可直接替换。', '', '## 无profiler正式端到端结果', '', '原版前2轮→原版完整图2轮→优化版分段图2轮→优化版完整图3轮→原版恢复2轮。相同GPU、完整ShareGPT512固定16rps、decode1/32/64、BF16、2048预算、0.9显存预算、prefix cache关闭。请求/usage全部核对，图/分配诊断不计入正式性能。', '', '|负载|对照|吞吐变化|TPOT p95变化|E2E p95变化|自身进程CPU时间变化|', '|---|---|---:|---:|---:|---:|']
for r in comparisons:
    if r['comparison'] == 'optimized_piece_vs_original':
        continue
    d = r['relative']
    lines.append(f"|{r['workload']}|{r['comparison']}|{d['output_token_throughput']:+.2%}|{d['p95_tpot_ms']:+.2%}|{d['p95_e2e_ms']:+.2%}|{r['cpu_seconds_change']:+.2%}|")
lines += ['', 'original_full_vs_original给出未改应用算法时的系统软件独立贡献；full_increment_on_optimized给出在冻结应用优化上的增量。optimized_full_vs_original是组合收益，不能全部归给图模式。CPU时间为共同自身PID的user+sys增量，跨全部线程；不包括已消失的短命进程，未采集CPU cycles。', '', '## 完整GSM8K与精度', '', '|阶段|正确/1319|准确率|格式失败|截断|', '|---|---:|---:|---:|---:|']
for p, q in quality.items():
    lines.append(f"|{p}|{q['correct']}|{q['accuracy']:.2%}|{q['format_failures']}|{q['length_finishes']}|")
for p, d in qdiff.items():
    lo, hi = d['paired_question_bootstrap_95']
    lines += ['', f"{p}相对前后原版逐题均值差{d['delta_accuracy'] * 100:+.2f}个百分点，条件配对bootstrap95%区间[{lo * 100:+.2f},{hi * 100:+.2f}]。"]
lines += ['', 'FP32/BF16计算规格与原权重不变不保证生成文本一致。完整图可能改变Attention launch参数与归约路径；准确率差区间只对记录答案条件化，不覆盖全部运行波动，不证明所有任务严格无损。优化分段图已有前轮GSM8K，本轮未额外重复测量，也不从不同轮答案直接推导图模式的精确质量差。', '', '## 形式化讨论、边界和复现', '', '正确性义务包括：descriptor与模式匹配、persistent输入地址稳定、每步输入/seq_lens/block_table更新先于同stream回放、输出弱引用在图pool中保持有效、未满足uniform/大小条件时回退。当前范围为单GPU同步、无adapter/speculative、Qwen2.5-7B BF16；依赖vLLM原生图机制，不声称已完成机器检查证明。实验阶段未使用AI/SMT求解器。', '', 'FA2完整捕获时GPU runner使用max_model_len预留安全范围；不能通过截断真实KV长度换取性能。当前kernel时间占比和CPU/GPU重叠均来自自身进程trace，不是SM利用率或实际DRAM流量，未更改硬件计数器权限。原版/优化版的矩阵、Attention和回读区间明细见summary.json。', '', '正式44个窗口、6699条固定工作量请求、5276道GSM8K题次；四组诊断另计。共享安装、权重、OS、驱动与GPU时钟未修改。默认关闭，性能/质量边界按实测保留。源代码、原始/中间数据、pip/GPU配置、CLI和编译缓存路径均在对应run目录。', '', '一键：现有Conda环境中`python tools/run_graph_runtime_study.py --gpu 2`；加--diagnostics-only只做诊断与源码候选筛选。逐步先matrix_census/build.py、graph_runtime/run.py、analyze.py、cache_probe.py，再graph_modes/run.py与本summarize.py。GPU需要已分配且空闲，出现同卡外部进程则停止自己的服务。', '', '![系统软件独立与组合收益](results.png)']
lines += ['', '主负载3%吞吐门槛：原版完整图、应用优化上的完整图增量、组合方案均未通过；次负载吞吐未退化。该门槛预先固定，不用延迟或局部CPU数据替换。候选保持默认关闭。']
for phase, d in diagnostic.items():
    if phase not in ['baseline', 'optimized']:
        continue
    full = diagnostic['full_' + phase]['census_host_by_actual_mode']['FULL']['mean_model_submit_ms']
    piece = d['census_host_by_actual_mode']['PIECEWISE']['mean_model_submit_ms']
    old = '2.56ms/步，FULL约0.24ms/步' if phase == 'baseline' else '2.65ms/步，FULL约0.16ms/步'
    lines = [line.replace(old, f'{piece:.2f}ms/步，FULL约{full:.2f}ms/步') for line in lines]
probe_observed = next((r for r in source_probe['rows'] if r['pattern'] == 'observed'))
text = '\n'.join(lines) + '\n'
text = text.replace('约节省43ns', f"约节省{probe_observed['median_saved_ns_per_call']:.0f}ns")
text = text.replace('0.0013ms', f"{probe_observed['estimated_saved_ms_per_29piece_step']:.4f}ms")
_artifacts.write_text(out / 'REPORT.md', text)
os.environ.setdefault('MPLCONFIGDIR', '/tmp/system-optimizer-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
names = plan['workloads']
for ax, key, title in [(axes[0], 'output_token_throughput', 'Throughput change (%)'), (axes[1], 'p95_tpot_ms', 'TPOT p95 change (%)')]:
    for i, comp in enumerate(['original_full_vs_original', 'full_increment_on_optimized', 'optimized_full_vs_original']):
        vs = [next((r for r in comparisons if r['workload'] == w and r['comparison'] == comp))['relative'][key] * 100 for w in names]
        ax.bar([j + (i - 1) * 0.25 for j in range(len(names))], vs, width=0.24, label=comp)
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_ylabel(title)
    ax.legend(fontsize=6)
fig.suptitle('System software graph granularity: independent and combined effects')
fig.savefig(_artifacts.output_file(out / 'results.png'), dpi=170)
fig.savefig(_artifacts.output_file(out / 'results.svg'))
plt.close(fig)
print(out)
