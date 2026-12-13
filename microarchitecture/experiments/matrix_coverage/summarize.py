"""Assemble the completed diagnostic evidence, including perturbation limits."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import collections, hashlib, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
run = Path(sys.argv[1]).resolve()
assert json.loads(_artifacts.read_text(run / 'status.json'))['status'] == 'completed'
out = _artifacts.analysis_directory(run)
_artifacts.mkdir(out, parents=True, exist_ok=True)
data = {phase: json.loads(_artifacts.read_text(run / phase / 'analysis.json')) for phase in ['baseline', 'fusion']}
cpu = {phase: json.loads(_artifacts.read_text(run / phase / 'cpu-analysis.json')) for phase in data}
perturb = {}
reweighted = {}

def bucket(m):
    return next((f'{lo}-{hi}' for lo, hi in [(1, 31), (32, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2048)] if lo <= m <= hi), 'other')
for phase, a in data.items():
    assert a['coverage']['unassigned_steps'] == 0
    logs = [json.loads(l) for l in _artifacts.read_text(run / phase / 'steps.jsonl').splitlines()]
    hist = {mode: collections.Counter((r['m'] for r in logs if r['mode'] == mode)) for mode in ['census', 'cuda']}
    n = {mode: sum(v.values()) for mode, v in hist.items()}
    tv = 0.5 * sum((abs(hist['census'][m] / n['census'] - hist['cuda'][m] / n['cuda']) for m in set(hist['census']) | set(hist['cuda'])))
    bh = {mode: collections.Counter() for mode in hist}
    for mode, h in hist.items():
        for m, count in h.items():
            bh[mode][bucket(m)] += count / n[mode]
    btv = 0.5 * sum((abs(bh['census'][b] - bh['cuda'][b]) for b in set(bh['census']) | set(bh['cuda'])))
    durations = {mode: json.loads(_artifacts.read_text(run / phase / f'{mode}-requests.json'))['duration_s'] for mode in hist}
    perturb[phase] = {'steps': n, 'exact_m_total_variation': tv, 'bucket_total_variation': btv, 'bucket_fractions': dict(bh), 'diagnostic_durations_s': durations, 'profile_duration_change': durations['cuda'] / durations['census'] - 1}
    support = {(r['m'], r['stage'], r['cg']): r for r in a['shape_rows'] if r['role'] == 'gate_up'}
    numerator = 0.0
    matched = 0
    missing = 0
    for r in logs:
        if r['mode'] != 'census':
            continue
        key = (r['m'], 'pure_decode' if r['prefill'] == 0 else 'prefill_mixed', r['cg'])
        if key in support:
            matched += 1
            if r['m'] in (32, 64):
                numerator += support[key]['mean_us'] * 28
        else:
            missing += 1
    reweighted[phase] = {'exact_supported_census_steps': matched, 'unsupported_census_steps': missing, 'estimated_fusion_gpu_us': numerator, 'fraction_of_census_elapsed': numerator / (durations['census'] * 1000000.0), 'method': 'Use only matching exact M/stage/CG GPU cost for fusion-eligible steps, normalized by separately observed census wall time; cross-run estimate, not exact end-to-end bound.'}
summary = {'run': str(run), 'diagnostic_only': True, 'full_workload_cuda': data, 'short_cpu': cpu, 'perturbation': perturb, 'reweighted': reweighted, 'formal_reference': 'application/experiments/bf16_fusion_dynamic/runs/20261211T030440Z/analysis/summary.json'}
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
b = data['baseline']
total = b['coverage']['all_nonmarker_kernel_us']
c = b['coverage']
lines = ['# 混合负载：真实矩阵形状与时间加权覆盖', '', '## 结论', '', f"原版完整512请求CUDA诊断中，矩阵路径占kernel时间{b['category_gpu_us']['GEMM/GEMV'] / total:.2%}，上投影占{c['gate_up_us'] / total:.2%}，下投影占{sum((r['gpu_us'] for r in b['shape_rows'] if r['role'] == 'down')) / total:.2%}。原融合覆盖M32/64，占步骤{c['fusion_step_fraction']:.2%}，但仅占上投影时间{c['fusion_fraction_of_up']:.2%}、全部kernel时间{c['fusion_fraction_of_all_kernels']:.2%}。", '', f"在固定执行序列、其他成本不变的Amdahl模型下，即使完全消掉这部分，kernel总工作时间的理想加速也仅约{1 / (1 - c['fusion_fraction_of_all_kernels']) - 1:.2%}；这不是端到端严格上界，因为到达时刻、批量和排队会变化。若局部仅快8%，按此模型总体kernel时间收益约{1 / (1 - c['fusion_fraction_of_all_kernels'] * (1 - 1 / 1.08)) - 1:.2%}，与既有混合负载未出现稳定收益相容。", '', '下一步的对象是更广泛的上投影形状和计算组织，而不是仅扩大固定32/64负载的测量次数。新pairdot原型由同一dot计算成对gate/up列，保留BF16投影舍入、原权重布局、运行时M；其独立筛选和服务消融另存，不能从本诊断直接宣称端到端收益。', '', '## 测量与归因方法', '', '本轮是诊断，不计入任何正式性能提升。沿用同一完整ShareGPT512、16rps固定到达时刻与106457输入/118431输出token；原版和旧融合候选各做一次无profiler形状普查、一次全负载CUDA-only trace，再做独立短CPU混合trace。短trace在停止接纳后导出，样本长度另记。', '', '实际M来自GPUModelRunner.execute_model在CUDA Graph padding与DP padding后的num_input_tokens，prefill/decode来自worker真实请求状态；lm_head的M来自真实sample_hidden_states。四个stream有序GPU标记将每步、模型和结果处理边界关联，CUDA Graph内部kernels也可归因。', '', 'Qwen 28层的QKV/O/gate-up/down顺序及固定N/K由当前源码和权重形状给出。只有每步恰好112个主矩阵kernel且融合位置校验通过时才分配角色；split-K reduce附着于前一个主矩阵调用，不当作另一次GEMM。两组所有步骤均通过校验。初版解析未归因数据保留，原始trace未修改。', '', '|实现|真实GPU步骤|未归因步骤|GPU kernel区间覆盖率|融合形状占全部kernel时间|', '|---|---:|---:|---:|---:|']
for phase, a in data.items():
    lines.append(f"|{phase}|{a['real_logged_steps']}|{a['coverage']['unassigned_steps']}|{a['nonmarker_kernel_busy_fraction']:.2%}|{a['coverage']['fusion_fraction_of_all_kernels']:.2%}|")
lines += ['', 'GPU覆盖率是kernel区间并集占时间跨度的比例，不是SM利用率。kernel分类时间使用总和；共享内存/寄存器为编译资源，不是硬件计数器。', '', '## 原版矩阵角色与形状范围', '', '|矩阵角色|GPU时间s|占全部kernel时间|', '|---|---:|---:|']
for role in ['qkv', 'attention_out', 'gate_up', 'down', 'lm_head']:
    v = sum((r['gpu_us'] for r in b['shape_rows'] if r['role'] == role))
    lines.append(f'|{role}|{v / 1000000.0:.3f}|{v / total:.2%}|')
lines += ['', '|上投影M范围|GPU时间s|占上投影时间|', '|---|---:|---:|']
for lo, hi in [(1, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2048)]:
    v = sum((r['gpu_us'] for r in b['shape_rows'] if r['role'] == 'gate_up' and lo <= r['m'] <= hi))
    lines.append(f"|{lo}-{hi}|{v / 1000000.0:.3f}|{v / c['gate_up_us']:.2%}|")
lines += ['', '## CPU与GPU衔接', '', '|实现|回读CPU墙钟ms|其中与GPU kernel重叠|模型提交CPU墙钟均值ms|', '|---|---:|---:|---:|']
for phase, a in cpu.items():
    read = a['scope_wall']['readback']
    model = a['scope_wall']['model_submit']
    lines.append(f"|{phase}|{read['elapsed_wall_ms']:.1f}|{read['kernel_overlap_fraction']:.2%}|{model['mean_wall_ms']:.3f}|")
lines += ['', '只统计CPU user_annotation，排除Kineto派生的gpu_user_annotation同名事件，避免重复计数。回读区间与GPU活动高度重叠支持依赖等待解释，不能把.tolist停留解释为Python转换占据同样比例的CPU计算，也不能精确把非重叠时间全部算成CPU工作。完整API与空隙统计见cpu-analysis.json。', '', '## 采集扰动与结论边界', '', '|实现|精确M分布TV距离|M区间分布TV距离|诊断采集时长变化|重加权融合成本/无profiler普查时长|', '|---|---:|---:|---:|---:|']
for phase, p in perturb.items():
    lines.append(f"|{phase}|{p['exact_m_total_variation']:.2%}|{p['bucket_total_variation']:.2%}|{p['profile_duration_change']:+.2%}|{reweighted[phase]['fraction_of_census_elapsed']:.2%}|")
lines += ['', '到达与输出工作量相同，profile仍会改变调度批量。精确M分布有明显变化，不能把profile直方图冒称未采样原版的精确分布。重加权仅对精确M/stage/CG相同的支持集使用测得成本，缺失支持数量完整报告；主要结论是旧融合覆盖成本很小，而非某个形状比例具有无限精度。', '', '## 复现与交付', '', '现有Conda Python中先执行application/experiments/matrix_census/build.py，再GPU_INDEX=2 PORT=18886 python microarchitecture/experiments/matrix_coverage/run.py。该诊断只读全局设置，overlay仅对子进程生效；真实形状、四标记trace、CPU scope、请求输出、usage、GPU遥测、版本与源码快照均在run目录。之后依次运行analyze.py、cpu_analysis.py、summarize.py。根目录tools/run_matrix_coverage_study.py提供串行入口。', '', '形式化讨论：标记与模型工作在同一有序CUDA stream上；假设单GPU、非speculative、无adapter、固定Qwen层结构。每步marker数量/顺序及矩阵数量守恒提供归因校验，不是浮点算法等价的机器证明。没有使用AI/SMT求解器或修改OS、驱动、时钟、共享库。后续源码优化必须独立数值、端到端与任务质量验证。', '', '![矩阵耗时分解](coverage.png)']
_artifacts.write_text(out / 'REPORT.md', '\n'.join(lines) + '\n')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/system-optimizer-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
roles = ['qkv', 'attention_out', 'gate_up', 'down', 'lm_head']
values = [100 * sum((r['gpu_us'] for r in b['shape_rows'] if r['role'] == role)) / total for role in roles]
axes[0].bar(roles, values, color='#4477aa')
axes[0].set_ylabel('Share of all GPU kernel time (%)')
axes[0].set_title('Full mixed workload: matrix roles')
axes[0].tick_params(axis='x', rotation=20)
axes[1].bar(['Step fraction', 'Up time fraction', 'All kernel time'], [c['fusion_step_fraction'] * 100, c['fusion_fraction_of_up'] * 100, c['fusion_fraction_of_all_kernels'] * 100], color=['#4477aa', '#228833', '#cc6677'])
axes[1].set_ylabel('Original M32/64 coverage (%)')
axes[1].set_title('Count coverage is not time coverage')
axes[1].tick_params(axis='x', rotation=15)
fig.suptitle('Qwen2.5-7B BF16, full ShareGPT512; diagnostic only')
fig.savefig(_artifacts.output_file(out / 'coverage.png'), dpi=170)
fig.savefig(_artifacts.output_file(out / 'coverage.svg'))
plt.close(fig)
print(out)
