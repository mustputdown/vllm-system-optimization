"""Link two completed revisions without counting copied reference data twice."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import source_check
import hashlib, json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
first = Path(sys.argv[1]).resolve()
ref = json.loads(_artifacts.read_text(first / 'dynamic-followup.json'))
second = Path(ref['path'])
out = _artifacts.analysis_directory(first)
a = json.loads(_artifacts.read_text(out / 'summary.json'))
b = json.loads(_artifacts.read_text(_artifacts.analysis_directory(second) / 'summary.json'))
assert json.loads(_artifacts.read_text(second / 'status.json'))['status'] == 'completed'

def mapping(data):
    return {r['workload']: r for r in data['comparison']}
aa, bb = (mapping(a), mapping(b))
v1, v2 = (a['compiler_variants'], b['compiler_variants'])
assert v2['variant_count'] == 1 and v2['runtime_total_variants'] == 1
checks = {'new_performance_windows': a['new_performance_windows'] + b['new_performance_windows'], 'new_requests': a['new_requests'] + b['new_requests'], 'new_quality_question_evaluations': a['new_quality_question_evaluations'] + b['new_quality_question_evaluations'], 'historical_windows_not_recounted': b['historical_performance_windows'], 'all_fixed_work': a['audit']['all_fixed_work'] and b['audit']['all_fixed_work'], 'zero_preemptions': a['audit']['all_zero_preemptions'] and b['audit']['all_zero_preemptions'], 'no_observed_foreign_gpu_processes': a['audit']['no_observed_foreign_gpu_processes'] and b['audit']['no_observed_foreign_gpu_processes'], 'kernel_frozen': a['kernel_frozen'] and b['kernel_frozen'], 'default_enabled': False, 'strict_task_accuracy_equivalence_proven': False}
checks['dynamic_activation_frozen'] = source_check(first, 'dynamic_activation_frozen', lambda: b['dynamic_activation_sha256'] == hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/source_bf16_fusion/dynamic_activation.py')).hexdigest())
assert checks['dynamic_activation_frozen']
for name, directory in [('qwen', 'source_bf16_fusion'), ('linear', 'source_bf16_gemm')]:
    meta = json.loads(_artifacts.read_text(ROOT / 'application/experiments' / directory / 'source-manifest.json'))
    checks[f'installed_{name}_source_unchanged'] = hashlib.sha256(_artifacts.read_bytes(Path(meta['source']))).hexdigest() == meta['baseline_sha256']
    assert checks[f'installed_{name}_source_unchanged']
for name in ['sched_schedstats', 'perf_event_paranoid']:
    checks[name] = _artifacts.read_text(Path('/proc/sys/kernel') / name).strip()
_artifacts.write_text(out / 'final-checks.json', json.dumps(checks, indent=2))
lines = ['# GPU矩阵路径继续优化：两版源码与编译问题定位', '', '本轮继续分析上投影矩阵，新增保留BF16投影舍入的gate/up＋SwiGLU融合源码。32/64实际矩阵形状采用融合实现，其他形状回退；没有改变权重、量化、输出长度或预算。全部候选默认关闭。', '', '## 端到端结果', '', '|负载|第一版相对原版吞吐|第二版相对前后原版吞吐|第二版TPOT p95变化|', '|---|---:|---:|---:|']
for name, r in bb.items():
    lines.append(f"|{name}|{aa[name]['relative']['output_token_throughput']:+.2%}|{r['relative']['output_token_throughput']:+.2%}|{r['relative']['p95_tpot_ms']:+.2%}|")
lines += ['', f"第二版ShareGPT的预设≥3%门禁通过：{b['performance_gate_passed']}。局部固定并发收益不能推广成混合负载普遍收益，也不自动启用候选。", '', '## 为什么第一版混合负载退化', '', f"第一版回退激活将TOTAL写成constexpr，服务生成{v1['variant_count']}个变体，{v1['variants_created_during_performance']}个在正式性能窗口内创建。第二版仅将TOTAL改成不特化的运行时整数，矩阵kernel和形状选择不变；服务缓存只生成{v2['variant_count']}个激活变体，在正式性能窗口内创建{v2['variants_created_during_performance']}个。TTIR、hash和窗口时间保留在两版run目录。该对照支持实时编译是退化原因，但不能把全部差值都精确归给JIT。", '', '第一版完整负结果保留。第二版前基线明确复用第一版最后恢复阶段的2轮和GSM8K；第二版候选3轮、恢复2轮及其GSM8K重新测量，报告未把历史数据再次算作新测量。', '', '## 从源码到硬件的证据链', '', '应用层修改Qwen2MLP.forward，使用有fake实现的CUDA custom op融合gate/up矩阵和SwiGLU，不按请求标签调预算。系统软件层通过实际Inductor代码确认FP32激活语义，并修复Triton动态维度过度特化。微体系结构层用真实三层权重轮换、CUDA Graph、5次交替配对和相同dot循环消融验证融合收益；不使用受限硬件计数器推测实际SM占用或DRAM流量。', '', 'M32/64的融合tile为16×64×64、4 warps、3 stages，编译分配72寄存器/线程、36864B共享内存。融合消除每层4×M×37888字节逻辑中间写读，M64约9.70MB；寄存器/共享内存仍约束驻留，不能只看减少kernel数。', '', '|相同dot循环的消融M|融合相对拆分加速|输出位级相同|', '|---|---:|---|']
for row in a['ablation']['rows']:
    lines.append(f"|{row['m']}|{row['fusion_speedup'] - 1:+.2%}|{row['bit_equal']}|")
lines += ['', 'eager CUDA激活与BF16 F.silu后乘法位级一致，但与实际编译后FP32 SiLU/multiply存在约0.00287 NRMSE。匹配编译语义后，独立11/17/23层、3种尺度、M32/64的最大误差约0.00028；保留投影BF16舍入，并验证回退、CUDA Graph、Torch编译。这个局部检查不等同全模型输出一致。', '', '## 完整质量评估', '', '|版本|前基线正确/1319|候选|新恢复基线|候选相对前后均值差（百分点）|配对bootstrap95%（百分点）|', '|---|---:|---:|---:|---:|---|']
for name, data in [('第一版', a), ('第二版', b)]:
    q = data['quality']
    delta = data['quality_difference']
    lo, hi = delta['paired_question_bootstrap_95']
    lines.append(f"|{name}|{q['baseline_before']['correct']}|{q['bf16_fusion']['correct']}|{q['baseline_after']['correct']}|{delta['delta_accuracy'] * 100:+.2f}|[{lo * 100:+.2f}, {hi * 100:+.2f}]|")
lines += ['', '第二版前基线为历史参照。区间是对已记录答案的逐题条件bootstrap，不覆盖全部批处理波动；区间含零不证明严格无损。计算位宽与舍入边界保持、局部数值验证通过，与全部任务准确率完全不降必须分开陈述。', '', '## 交付与复现', '', f"去掉重复历史数据，共新测{checks['new_performance_windows']}个性能窗口、{checks['new_requests']}条固定工作量请求、{checks['new_quality_question_evaluations']}道质量题次。没有抢占或采样观测到的同卡外部进程；原始逐请求文本、usage、CPU/GPU遥测、源码/编译快照、配置、错误与中间JSON/CSV均保留。", '', f'[第一版完整报告](REPORT.md) · [第二版完整报告]({os.path.relpath(_artifacts.analysis_directory(second) / 'REPORT.md', out)}) · [最终检查](final-checks.json)', '', '现有Conda环境中：`python tools/run_bf16_fusion_study.py --gpu 2`。脚本顺序执行筛选、独立验证、第一版完整对照与质量、相同dot消融、第二版独立验证/对照与质量；最后生成两版报告和本索引。GPU需已分配且空闲，模型和数据沿用本项目缓存。没有运行时AI/形式化求解器依赖。形式化规格、浮点近似边界与相关Triton实现比较在完整报告。', '', '共享site-packages、权重、OS配置、GPU时钟未修改。下一步应扩大矩阵形状覆盖，并在编译层保持原生回退路径，避免为少数形状收益增加所有形状的host开销；不能把相对第一版退化路径的恢复当成相对原版的新收益。']
lines += ['', '编译缓存前置条件：本轮两版代码首次引入时使用各自的新编译key。为复现第一版对未见prefill形状的实时JIT，顺序脚本默认给子进程分配全新的VLLM_CACHE_ROOT命名空间；不会删除共享缓存。显式加--reuse-compiler-cache可研究热缓存，但已缓存形状会掩盖第一版开销，不能与首次编译结果混为同一条件。实际cache路径、变体TTIR、生成时间均保留。']
_artifacts.write_text(out / 'INDEX.md', '\n'.join(lines) + '\n')
print(out / 'INDEX.md')
