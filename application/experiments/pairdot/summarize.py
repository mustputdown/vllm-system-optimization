"""Audit four-way ablations and quality; report source/shape scope explicitly."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.service_analysis import audit_service
from common.provenance import source_check, source_hash_matches
import hashlib, json, statistics, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
run = Path(sys.argv[1]).resolve()
assert json.loads(_artifacts.read_text(run / 'status.json'))['status'] == 'completed'
audit_service(run)
audit = json.loads(_artifacts.read_text(run / 'audit.json'))
assert audit['all_fixed_work'] and audit['all_zero_preemptions'] and audit['no_observed_foreign_gpu_processes']
rows = json.loads(_artifacts.read_text(run / 'progress.json'))
plan = json.loads(_artifacts.read_text(run / 'plan.json'))
keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
comparisons = []
for name in plan['workloads']:
    controls = [r for r in rows if r['workload'] == name and r['phase'].startswith('baseline_')]
    baseline = {k: statistics.mean((r[k] for r in controls)) for k in keys}
    for phase in ['lt_only', 'pairdot_only', 'combined']:
        vals = [r for r in rows if r['workload'] == name and r['phase'] == phase]
        candidate = {k: statistics.mean((r[k] for r in vals)) for k in keys}
        comparisons.append({'workload': name, 'phase': phase, 'baseline': baseline, 'candidate': candidate, 'relative': {k: candidate[k] / baseline[k] - 1 for k in keys}, 'candidate_all_above_all_controls': min((r[keys[0]] for r in vals)) > max((r[keys[0]] for r in controls)), 'candidate_raw_tps': [r[keys[0]] for r in vals], 'control_raw_tps': [r[keys[0]] for r in controls]})
quality = {p: json.loads(_artifacts.read_text(run / p / 'gsm8k.json')) for p in ['baseline_before', 'combined', 'baseline_after']}
for q in quality.values():
    assert q['n'] == 1319
a, b, c = [np.array([r['correct'] for r in quality[p]['requests']], dtype=float) for p in ['baseline_before', 'baseline_after', 'combined']]
diff = c - (a + b) / 2
rng = np.random.default_rng(20261216)
boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)]
qdiff = {'delta_accuracy': float(diff.mean()), 'paired_question_bootstrap_95': np.percentile(boots, [2.5, 97.5]).tolist(), 'limitation': 'Conditional on recorded outputs; run/batch variability not fully covered; does not prove all-task equivalence.'}
source = run / 'source_bf16_pairdot'
manifest = json.loads(_artifacts.read_text(source / 'source-manifest.json'))
unchanged = source_check(run, 'installed_source_unchanged', lambda: hashlib.sha256(_artifacts.read_bytes(Path(manifest['source']))).hexdigest() == manifest['baseline_sha256'])
assert unchanged
frozen = source_check(run, 'source_frozen', lambda: all(source_hash_matches(run, ROOT / 'application/experiments/source_bf16_pairdot' / n) for n in ['kernel.py', 'runtime.py']) and _artifacts.read_bytes(source / 'routing.json') == (ROOT / 'application/experiments/data/pairdot/routing.json').read_bytes())
assert frozen
combined = [r for r in comparisons if r['phase'] == 'combined']
primary = next((r for r in combined if r['workload'] == 'sharegpt512'))
gate = primary['relative'][keys[0]] >= 0.03 and all((r['relative'][keys[0]] >= -0.02 for r in combined))
summary = {'run': str(run), 'comparisons': comparisons, 'quality': {p: {k: q[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes']} for p, q in quality.items()}, 'quality_difference': qdiff, 'audit': audit, 'source_frozen': frozen, 'installed_source_unchanged': unchanged, 'performance_gate_passed': gate, 'default_enabled': False, 'strict_task_equivalence_proven': False, 'prior_diagnostic': 'microarchitecture/experiments/matrix_coverage/runs/20261211T050643Z/analysis/REPORT.md', 'development_screen': 'microarchitecture/experiments/matrix_coverage/runs/pairdot/20261211T065509Z/measurements.json', 'heldout_validation': 'application/experiments/source_bf16_pairdot/runs/validation/20261211T065939Z/results.json'}
if _artifacts.exists(run / 'study-context.json'):
    summary['study_context'] = json.loads(_artifacts.read_text(run / 'study-context.json'))
context = summary.get('study_context', {})
diagnostic = Path(context['diagnostic'])
validation = Path(context['validation'])
diag = json.loads(_artifacts.read_text(diagnostic / 'baseline/analysis.json'))
validation_data = json.loads(_artifacts.read_text(validation / 'results.json'))
summary['prior_diagnostic'] = str(_artifacts.analysis_directory(diagnostic) / 'REPORT.md')
summary['heldout_validation'] = str(validation / 'results.json')
summary['development_screen'] = json.loads(_artifacts.read_text(source / 'routing.json'))['source']
if _artifacts.exists(run / 'reference.json'):
    summary['reference'] = json.loads(_artifacts.read_text(run / 'reference.json'))
reference_names = {p['name'] for p in plan['phases'] if p.get('reference_only')}
summary['reference_windows'] = sum((r['phase'] in reference_names for r in rows))
summary['fresh_windows'] = len(rows) - summary['reference_windows']
out = _artifacts.analysis_directory(run)
_artifacts.mkdir(out, parents=True, exist_ok=True)
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
lines = ['# 单次矩阵乘融合：形状覆盖与端到端消融', '', '## 问题和方法', '', '前一轮完整混合负载诊断显示：GEMM占GPU kernel时间79.33%，gate/up占42.98%；旧M32/64融合只覆盖2.46%的全部kernel时间。于是优化对象转为更广泛的gate/up形状。新kernel不修改权重布局，以列映射在一次dot内计算gate/up，保留BF16投影舍入，再执行FP32 SiLU/multiply，输出BF16。', '', '系统软件层将M作为不特化运行时整数；离线冻结16个形状锚点，按实际M最近锚点选择tile（同距离取较小值），不读取请求标签、答案或未来长度。32<=M<=2048使用融合，其余原GEMM回退；所有已选配置在服务warmup预编译，避免新形状触发首次编译。组合方案在其余线性路径使用旧cuBLASLt冻结分派，MLP上投影已由pairdot接管，不将两种收益简单相加。', '', '真实9/13/19层三权重轮换，24种配置、16个M筛选，FP32参考投影舍入BF16后比较。独立11/17/23层、18个未参与筛选的形状及3种输入尺度，共162组数值检查最大NRMSE0.0002813；独立性能最差约0.9979倍，回退、CUDA Graph和Torch编译一致性通过。配置选择已冻结，未根据独立验证结果重新挑选。', '', '## 正式无profiler服务消融', '', '同一GPU2，原版2轮→仅cuBLASLt2轮→仅pairdot2轮→组合3轮→恢复2轮；所有阶段预算2048、BF16、prefix cache关闭，完整ShareGPT512固定16rps、输入106457/输出118431 token，decode1/32/64各固定256输入、384输出。主门槛仍为ShareGPT吞吐至少+3%、次负载退化不超过2%。分位数为逐轮分位数均值。', '', '|负载|方案|token/s|相对前后原版吞吐|TPOT p95变化|三轮候选均高于所有对照*|', '|---|---|---:|---:|---:|---|']
for r in comparisons:
    lines.append(f"|{r['workload']}|{r['phase']}|{r['candidate'][keys[0]]:.1f}|{r['relative'][keys[0]]:+.2%}|{r['relative']['p95_tpot_ms']:+.2%}|{r['candidate_all_above_all_controls']}|")
lines += ['', '*组合方案3轮，其余源码消融2轮。该列只表示本次窗口分离，不是总体统计保证。', '', f'组合性能门禁通过：{gate}。默认启用：False。性能与质量分别判断，不从局部微基准直接推出主负载成功。', '', '## 完整GSM8K与精度边界', '', '|阶段|正确/1319|准确率|格式失败|截断|', '|---|---:|---:|---:|---:|']
if reference_names:
    lines.insert(2, '本报告为修正后的继续实验：前一运行的组合阶段曾因PYTHONPATH覆盖未启用pairdot，已中止并标无效；仅复用其已完成且正确启用的baseline_before、lt_only、pairdot_only，共24个窗口，来源与原文见reference.json。真正组合3轮及恢复2轮重新测量，共20个新窗口。无效组合数据未纳入比较或累计。')
for p, q in quality.items():
    lines.append(f"|{p}|{q['correct']}|{q['accuracy']:.2%}|{q['format_failures']}|{q['length_finishes']}|")
lo, hi = qdiff['paired_question_bootstrap_95']
lines += ['', f'组合相对前后逐题均值差{diff.mean() * 100:+.2f}个百分点，条件配对bootstrap95%区间[{lo * 100:+.2f},{hi * 100:+.2f}]。批处理本身可能改变浮点路径；区间不覆盖所有运行间变化，不能证明全部任务严格无损。', '', '## 三层定位与机制', '', '应用层：Qwen2MLP.forward接入有fake实现的CUDA custom op，保留模型数学边界与原权重。系统软件层：Triton近邻形状分派、warmup、动态M和cuBLASLt库算法消融；没有OS全局设置变化。微体系结构层：从两组dot改为一次成对dot，并比较tile、寄存器、共享内存与spill；独立局部结果验证了多个形状的加速，但不能将其全部归给单个资源指标。', '', '编译分配的寄存器和共享内存并非实际occupancy；本轮未取得SM/DRAM硬件计数器。较快kernel也可能使用更多寄存器，例如新M32/64配置140寄存器/线程、61440B共享内存；不能宣称寄存器越少越快。', '', '形式化讨论：令G=R_BF16(XWgᵀ)、U=R_BF16(XWuᵀ)，目标Y=R_BF16((float(G)×sigmoid(float(G)))×float(U))。列映射只改变同一dot中输出列的组织，不重排原权重存储，也不改变每列对应的输入/权重。掩码确保越界tile不写有效输出之外；原位参数不写入。FP32归约顺序与近似sigmoid仍可能导致位差，数值检查和GSM8K需单独报告。只讨论这些证明义务，未使用AI/SMT求解器，也未声称机器检查等价证明。', '', '相关实现比较对象是vLLM0.10.1默认F.linear＋Inductor激活、已有cuBLASLt分派与旧双dot融合。Triton tile和epilogue融合属于成熟技术，本实验贡献范围是当前原生权重、舍入边界、动态形状和端到端证据链，不声称首次发明融合矩阵算法。', '', '## 交付与复现', '', '源码overlay、冻结routing、库算法表、pip/GPU/CPU配置、逐请求文本与usage、CPU/GPU遥测、各阶段原始/中间JSON和CSV均在run目录。正式44个性能窗口、6699条固定工作量请求，3957道质量题次；诊断与微基准不重复计入。共享安装及权重未修改，默认关闭。', '', '现有Conda中先构建source_bf16_pairdot/build.py，再运行独立validate.py，最后GPU_INDEX=2 PORT=18884 python application/experiments/pairdot/run.py。根tools/run_matrix_coverage_study.py串行完成诊断、筛选、独立验证、消融、质量和汇总；需要已分配且空闲GPU、现有本地模型/数据。', '', '![四方案端到端比较](results.png)']
text = '\n'.join(lines) + '\n'
text = text.replace('79.33%', f"{diag['category_gpu_us']['GEMM/GEMV'] / diag['coverage']['all_nonmarker_kernel_us']:.2%}")
text = text.replace('42.98%', f"{diag['coverage']['gate_up_us'] / diag['coverage']['all_nonmarker_kernel_us']:.2%}")
text = text.replace('2.46%', f"{diag['coverage']['fusion_fraction_of_all_kernels']:.2%}")
text = text.replace('0.0002813', f"{validation_data['max_nrmse']:.7f}")
text = text.replace('0.9979', f"{min((r['speedup'] for r in validation_data['performance'])):.4f}")
_artifacts.write_text(out / 'REPORT.md', text)
print(out)
