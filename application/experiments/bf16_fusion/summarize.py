"""Finalize an executed, audited trial; never infer missing measurements."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.service_analysis import audit_service
from common.provenance import source_check, source_hash_matches
import collections, hashlib, json, statistics, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
run = Path(sys.argv[1]).resolve()
assert json.loads(_artifacts.read_text(run / 'status.json'))['status'] == 'completed'
out = _artifacts.analysis_directory(run)
_artifacts.mkdir(out, parents=True, exist_ok=True)
audit_service(run)
audit = json.loads(_artifacts.read_text(run / 'audit.json'))
assert audit['all_fixed_work'] and audit['all_zero_preemptions'] and audit['no_observed_foreign_gpu_processes']
progress = json.loads(_artifacts.read_text(run / 'progress.json'))
plan = json.loads(_artifacts.read_text(run / 'plan.json'))
keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
comparison = []
for name in plan['workloads']:
    a = [r for r in progress if r['phase'] == 'baseline_before' and r['workload'] == name]
    b = [r for r in progress if r['phase'] == 'baseline_after' and r['workload'] == name]
    c = [r for r in progress if r['phase'] == 'bf16_fusion' and r['workload'] == name]
    base = {k: statistics.mean((r[k] for r in a + b)) for k in keys}
    candidate = {k: statistics.mean((r[k] for r in c)) for k in keys}
    comparison.append({'workload': name, 'baseline': base, 'candidate': candidate, 'relative': {k: candidate[k] / base[k] - 1 for k in keys}, 'raw_tps': {'baseline_before': [r[keys[0]] for r in a], 'candidate': [r[keys[0]] for r in c], 'baseline_after': [r[keys[0]] for r in b]}, 'candidate_all_above_all_baselines': min((r[keys[0]] for r in c)) > max((r[keys[0]] for r in a + b)), 'baseline_throughput_drift': statistics.mean((r[keys[0]] for r in b)) / statistics.mean((r[keys[0]] for r in a)) - 1})
quality = {p: json.loads(_artifacts.read_text(run / p / 'gsm8k.json')) for p in ['baseline_before', 'bf16_fusion', 'baseline_after']}
assert all((q['n'] == 1319 for q in quality.values()))
a, b, c = [np.array([r['correct'] for r in quality[p]['requests']], dtype=float) for p in ['baseline_before', 'baseline_after', 'bf16_fusion']]
diff = c - (a + b) / 2
rng = np.random.default_rng(20261215)
boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)]
quality_diff = {'delta_accuracy': float(diff.mean()), 'paired_question_bootstrap_95': np.percentile(boots, [2.5, 97.5]).tolist(), 'limitation': 'Conditional on recorded outputs; batch/run variation not fully covered. CI containing zero does not prove strict no-loss.'}
coverage = []
for phase in quality:
    logs = [json.loads(line) for line in _artifacts.read_text(run / phase / 'scheduler-steps.jsonl').splitlines()]
    for file in _artifacts.glob_files(run / phase, '*-rep*.json'):
        d = json.loads(_artifacts.read_text(file))
        steps = [r for r in logs if d['window_start'] <= r['wall_time'] <= d['window_end'] and r['total_tokens'] > 0]

        def padded(n):
            return n if n > 512 or n in (1, 2, 4) else 4 if n == 3 else (n + 7) // 8 * 8
        hist = collections.Counter((padded(r['total_tokens']) for r in steps))
        coverage.append({'phase': phase, 'file': file.name, 'steps': len(steps), 'estimated_hits': hist[32] + hist[64], 'estimated_fraction': (hist[32] + hist[64]) / len(steps) if steps else None, 'histogram': dict(hist), 'limitation': 'Approximation using scheduler/graph padding; final buffered steps may be absent.'})
manifest = json.loads(_artifacts.read_text(run / 'source_bf16_fusion/source-manifest.json'))
unchanged = source_check(run, 'installed_qwen_source_unchanged', lambda: hashlib.sha256(_artifacts.read_bytes(Path(manifest['source']))).hexdigest() == manifest['baseline_sha256'])
assert unchanged
frozen = source_check(run, 'kernel_frozen', lambda: source_hash_matches(run, ROOT / 'application/experiments/source_bf16_gemm/fused_swiglu.py'))
assert frozen
primary = next((r for r in comparison if r['workload'] == plan['acceptance']['primary']))
performance_gate = primary['relative'][keys[0]] >= 0.03 and all((r['relative'][keys[0]] >= -0.02 for r in comparison))
summary = {'run': str(run), 'comparison': comparison, 'quality': {p: {k: q[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes']} for p, q in quality.items()}, 'quality_difference': quality_diff, 'coverage': coverage, 'audit': audit, 'installed_qwen_source_unchanged': unchanged, 'kernel_frozen': frozen, 'performance_gate_passed': performance_gate, 'strict_task_losslessness_proven': False, 'default_enabled': False}
summary['historical_reference'] = json.loads(_artifacts.read_text(run / 'reference.json')) if _artifacts.exists(run / 'reference.json') else None
reference_names = {p['name'] for p in plan['phases'] if p.get('reference_only')}
historical = len(reference_names)
summary['historical_performance_windows'] = sum((r['phase'] in reference_names for r in progress))
summary['new_performance_windows'] = len(progress) - summary['historical_performance_windows']
summary['new_requests'] = sum((r['completed'] for r in progress if r['phase'] not in reference_names))
summary['new_quality_question_evaluations'] = 1319 * (len(quality) - historical)
summary['historical_quality_question_evaluations'] = 1319 * historical
if _artifacts.exists(run / 'dynamic_activation.py'):
    summary['dynamic_activation_sha256'] = hashlib.sha256(_artifacts.read_bytes(run / 'dynamic_activation.py')).hexdigest()
if not _artifacts.exists(run / 'compiler-variants.json'):
    subprocess.run([sys.executable, str(ROOT / 'system_software/experiments/bf16_fusion/analyze.py'), str(run)], check=True)
summary['compiler_variants'] = json.loads(_artifacts.read_text(run / 'compiler-variants.json'))
if _artifacts.exists(run / 'ablation.json'):
    path = Path(json.loads(_artifacts.read_text(run / 'ablation.json'))['path'])
    assert json.loads(_artifacts.read_text(path / 'status.json'))['status'] == 'completed'
    summary['ablation_source'] = str(path)
    summary['ablation'] = json.loads(_artifacts.read_text(path / 'measurements.json'))
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
lines = ['# BF16 矩阵与SwiGLU融合：服务对照结果', '', '## 研究问题与方法', '', '在上一轮主负载无明显收益后，直接分析上投影矩阵及激活边界。新kernel在同一CTA内计算gate/up两个FP32累加矩阵，先分别舍入BF16，再用FP32 sigmoid/multiply，最后输出BF16。没有改权重、量化、减少token或调整调度预算。按实测形状M=32/64选择冻结tile(16,64,64,4 warps,3 stages)，其他M走原GEMM与匹配实际Inductor路径的激活。基线独立使用原版，不叠加上一轮cuBLASLt优化。', '', '真实9/13/19层轮换超过L2工作集，7种M、8种配置开发筛选；固定配置在未参与筛选的11/17/23层和0.1/1/3输入尺度通过18组数值检查、fallback、CUDA Graph和Torch编译检查。初轮eager CUDA激活与服务编译激活存在舍入差异，仅保留作探索，正式选择使用修正后的编译语义实验。', '', '## 无profiler端到端测量', '', '原版前2轮→候选3轮→恢复2轮，同一GPU2，预算2048，prefix cache关闭。完整ShareGPT512沿用固定16 req/s到达，106457输入/118431输出token；decode1/32/64固定256输入、384输出。各阶段另做1319题GSM8K。分位数是逐轮分位数的均值。', '', '|负载|原版token/s|候选token/s|吞吐变化|TPOT p95变化|基线前后漂移|', '|---|---:|---:|---:|---:|---:|']
for r in comparison:
    lines.append(f"|{r['workload']}|{r['baseline'][keys[0]]:.1f}|{r['candidate'][keys[0]]:.1f}|{r['relative'][keys[0]]:+.2%}|{r['relative']['p95_tpot_ms']:+.2%}|{r['baseline_throughput_drift']:+.2%}|")
lines += ['', f'主负载预设门禁：ShareGPT吞吐≥3%，次负载回退≤2%。性能门禁通过：{performance_gate}。默认启用：False。小样本趋势不能推广为所有负载收益。', '', '## 完整任务质量', '', '|阶段|正确/1319|准确率|', '|---|---:|---:|']
if historical:
    lines.insert(2, '第二版仅把回退激活TOTAL改成不特化的运行时整数，算术/矩阵tile不变。前基线2轮及其GSM8K明确复用第一版最后恢复阶段的原文；候选3轮和恢复2轮为本轮新测，reference.json记录来源，不重复计数历史数据。报告表中的前基线是历史参照，非本轮重新采集。')
for p, q in quality.items():
    lines.append(f"|{p}|{q['correct']}|{q['accuracy']:.2%}|")
lo, hi = quality_diff['paired_question_bootstrap_95']
lines += ['', f'候选相对前后逐题均值差{diff.mean() * 100:+.2f}个百分点；题目配对bootstrap95%区间[{lo * 100:.2f},{hi * 100:.2f}]。这不证明全部任务精度完全不降或文本位级相同。完整答案与每题正确性保留在原始文件。', '', '## 三层定位与形式化讨论', '', '应用层：调用点Qwen2MLP.forward，将原gate_up_proj→SiluAndMul替换为带fake实现的CUDA custom op；仅支持本轮无adapter单GPU BF16非量化模型。源权重数值不变，未知M回退。源码补丁与版本hash在运行快照。', '', '系统软件层：针对实际Inductor生成代码匹配激活语义，Triton3.3.1编译两个tensor-core dot及融合epilogue。没有把eager Python表达式和编译后执行语义混为一谈。cuBLASLt旧优化作为局部对照，不将收益叠加计算。编译资源记录来自compiler，不是硬件计数器。', '', '微体系结构层：融合省掉上投影BF16中间矩阵的一次写和一次读，每层逻辑流量4×M×37888字节；M64约9.70MB。但权重每层约271.58MB，且双累加器影响寄存器与共享内存。该字节数是逻辑访问推导，不是实测DRAM流量。必须使用相同dot循环的拆分/融合消融来区分换矩阵kernel和省激活流量的贡献。原128并发trace激活约4.13µs/层，单纯省激活仅约0.116ms/步，不足解释任意大收益。', '', '形式化规格：令R为BF16舍入，G=R(XWgᵀ)、U=R(XWuᵀ)，目标输出为R((float(G)×sigmoid(float(G)))×float(U))。保持R边界，但FP32加法次序、近似sigmoid仍可能导致少量位差；数值测试不能替代全模型质量验证。形式化验证仅在报告讨论，未使用AI/SMT求解器，也未声称已有机器检查证明。', '', '## 相关实现和局限', '', '比较对象是本机vLLM0.10.1默认F.linear＋Inductor融合激活及上一轮cuBLASLt精度约束算法。采用成熟Triton tensor-core GEMM技术，不宣称发明矩阵乘或首次提出算子融合。BF16累加、Tensor Core与编译优化行为以当前版本为范围。[Triton官方融合矩阵教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)给出融合激活的标准模式；本实验额外保留vLLM投影舍入边界并验证实际服务收益。', '', 'GPU计数器权限未放开，未修改OS/驱动/时钟/共享库。遥测不能排除所有未采样干扰。校准和相邻负载是在开发中选择的，不作为盲测泛化证据。原始/中间/结果数据、源码快照、环境、逐请求文本和固定工作量审计见summary.json与run目录。']
if 'ablation' in summary:
    lines += ['', '## 相同矩阵循环的融合消融', '', '|M|拆分耗时µs/层|融合耗时µs/层|融合相对拆分变化|输出位级相同|', '|---|---:|---:|---:|---|']
    for r in summary['ablation']['rows']:
        a = statistics.median(r['paired_ms']['unfused']) * 1000
        b = statistics.median(r['paired_ms']['fused']) * 1000
        lines.append(f"|{r['m']}|{a:.2f}|{b:.2f}|{b / a - 1:+.2%}|{r['bit_equal']}|")
    lines += ['', '拆分与融合共用相同dot/tile循环，独立轮换11/17/23层。关闭融合后先写两个BF16投影再运行同一激活。这一消融约束了矩阵实现差异，但编译资源分配仍可能变化；不将逻辑字节减少量当成实测DRAM带宽。']
lines += ['', '![端到端对照与逐轮漂移](results.png)']
v = summary['compiler_variants']
lines += ['', '## 动态形状编译证据', '', f"该服务缓存有{v['variant_count']}个激活变体，运行时TOTAL的变体{v['runtime_total_variants']}个；在正式性能窗口内创建{v['variants_created_during_performance']}个。TTIR代表样本与原路径/hash见run目录。缓存时间戳证明实时形状特化，不直接测量总编译耗时，也不能单独证明全部端到端退化都由JIT引起。"]
_artifacts.write_text(out / 'REPORT.md', '\n'.join(lines) + '\n')
print(out)
