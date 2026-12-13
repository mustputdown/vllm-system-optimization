"""Join measured application, system-software, GPU mechanism, and quality data."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('application', type=Path)
p.add_argument('numa', type=Path)
p.add_argument('micro', type=Path)
p.add_argument('quality', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--balanced', type=Path)
a = p.parse_args()
_artifacts.mkdir(a.output, parents=True, exist_ok=True)
app = json.loads(_artifacts.read_text(a.application / 'aggregate.json'))
numa = json.loads(_artifacts.read_text(a.numa / 'aggregate.json'))
keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
comparison = []
for workload in dict.fromkeys((x['workload'] for x in app)):
    base = [x for x in app if x['workload'] == workload and x['phase'] in ['baseline_before', 'baseline_after']]
    assert len(base) == 2
    b = {k: statistics.mean((x[k] for x in base)) for k in keys}
    for row in app:
        if row['workload'] == workload and (not row['phase'].startswith('baseline_')):
            comparison.append({'scope': 'application', 'workload': workload, 'phase': row['phase'], 'absolute': {k: row[k] for k in keys}, 'relative': {k: row[k] / b[k] - 1 for k in keys}})
    nr = json.loads(_artifacts.read_text(a.numa / 'reference.json'))
    numa_reference = json.loads(_artifacts.read_text(Path(nr['path']) / 'aggregate.json'))
    before = next((x for x in numa_reference if x['workload'] == workload and x['phase'] == nr['phase']))
    restore = next((x for x in numa if x['workload'] == workload and x['phase'] == 'numa_restore'))
    local = next((x for x in numa if x['workload'] == workload and x['phase'] == 'numa_local'))
    b = {k: (before[k] + restore[k]) / 2 for k in keys}
    comparison.append({'scope': 'system_software', 'workload': workload, 'phase': 'numa_local', 'absolute': {k: local[k] for k in keys}, 'relative': {k: local[k] / b[k] - 1 for k in keys}})
if a.balanced:
    balanced_rows = json.loads(_artifacts.read_text(a.balanced / 'aggregate.json'))
    for workload in dict.fromkeys((x['workload'] for x in app)):
        before = next((x for x in app if x['workload'] == workload and x['phase'] == 'baseline_after'))
        after = next((x for x in balanced_rows if x['workload'] == workload and x['phase'] == 'baseline_after'))
        row = next((x for x in balanced_rows if x['workload'] == workload and x['phase'] == 'adaptive_balanced'))
        b = {k: (before[k] + after[k]) / 2 for k in keys}
        comparison.append({'scope': 'application_v2', 'workload': workload, 'phase': 'adaptive_balanced', 'absolute': {k: row[k] for k in keys}, 'relative': {k: row[k] / b[k] - 1 for k in keys}})
quality = {name: json.loads(_artifacts.read_text(a.quality / name / 'gsm8k.json')) for name in ['baseline', 'dirty_rows', 'adaptive_balanced']}
baseline = np.array([x['correct'] for x in quality['baseline']['requests']], dtype=np.int8)
quality_summary = {}
rng = np.random.default_rng(20261210)
for name, d in quality.items():
    candidate = np.array([x['correct'] for x in d['requests']], dtype=np.int8)
    diff = candidate - baseline
    boots = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)])
    quality_summary[name] = {k: d[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes', 'duration_s', 'output_tokens', 'output_token_throughput']}
    quality_summary[name].update(delta_accuracy=float(diff.mean()), paired_bootstrap_95=list(map(float, np.percentile(boots, [2.5, 97.5]))), baseline_correct_candidate_wrong=int(np.sum((baseline == 1) & (candidate == 0))), baseline_wrong_candidate_correct=int(np.sum((baseline == 0) & (candidate == 1))))
micro = json.loads(_artifacts.read_text(a.micro / 'measurements.json'))
traces = {name: json.loads(_artifacts.read_text(a.micro / f'{name}.trace-summary.json')) for name in ['baseline', 'dirty']}
combined = {'sources': {k: str(getattr(a, k).resolve()) for k in ['application', 'numa', 'micro', 'quality'] + (['balanced'] if a.balanced else [])}, 'comparisons': comparison, 'quality': quality_summary, 'transfer_trace': {k: {m: v[m] for m in ['copies', 'dur_us_sum']} for k, v in traces.items()}, 'notes': ['Per-run percentiles averaged, not pooled request percentile.', 'Reference historical baseline is explicit and not counted twice.', 'No universal optimality or hardware SM/DRAM PMU claim.', 'Quality runtime uses EOS and variable actual output counts; not a fixed-work throughput comparison.']}
_artifacts.write_text(a.output / 'summary.json', json.dumps(combined, indent=2))
lines = ['# 通用源码、动态资源分配与跨层验证', '', '## 方法与提交范围', '', '两类应用源码干预分别测量：BlockTable脏行冗余传输消除；基于历史步时和当前decode状态的动态prefill预算及稳定decode优先。后者不读取workload标签、未来长度或答案。三种固定负载、每种两轮，原版前后对照与512/2048/4096静态预算同时保留。35ms是软控制目标，不是已证明SLO。', '', '## 多负载相对变化', '', '相对各负载前后原版基线均值；负的时延变化表示下降。', '', '|层|策略|负载|吞吐变化|TTFT p95变化|TPOT p95变化|E2E p95变化|', '|---|---|---|---:|---:|---:|---:|']
for x in comparison:
    r = x['relative']
    lines.append(f"|{x['scope']}|{x['phase']}|{x['workload']}|{r[keys[0]]:+.2%}|{r[keys[1]]:+.2%}|{r[keys[2]]:+.2%}|{r[keys[3]]:+.2%}|")
lines += ['', '## 完整GSM8K质量验证', '', '|实现|正确/总数|准确率|相对基线百分点|差值95%区间（百分点）|格式失败|截断|', '|---|---:|---:|---:|---|---:|---:|']
for name, d in quality_summary.items():
    lo, hi = d['paired_bootstrap_95']
    lines.append(f"|{name}|{d['correct']}/{d['n']}|{d['accuracy']:.2%}|{100 * d['delta_accuracy']:+.2f}|[{100 * lo:.2f}, {100 * hi:.2f}]|{d['format_failures']}|{d['length_finishes']}|")
lines += ['', '同一题目配对bootstrap10000次，seed20261210。未检测到下降不等于严格无损；调度可改变batch浮点路径。区间基于题目重采样，不覆盖全部运行间漂移。任务质量不由token长度检查或随机张量误差替代。', '', '## GPU传输机制', '', '独立64步Torch trace，原版HtoD ' + str(traces['baseline']['copies']) + ' 次，脏行版 ' + str(traces['dirty']['copies']) + ' 次。该受控窗口每16步变更一次所有行；无变更期间省去传输，设备table内容校验一致。完整微基准包含1/32/128/256行和三种变更模式，所有原始时间与计数在measurements.json。局部省时不视为完整服务加速。', '', '## 形式化讨论', '', '对BlockTable，以脏区D覆盖所有未同步CPU变更作为归纳不变量。API写入把行加入D；commit复制D与活跃前缀交集，保留未激活后缀，保证活跃前缀两端一致；clear同时清零两端。依赖原版同步单流与CPU缓冲生命周期；绕过API修改view的插件需回退，未证明任意异步写安全。', '', '动态控制器维持活跃decode数n_d≤budget≤H，仍调用原版KV/上下文/终止检查。原型只验证同步单GPU文本；不证明持续过载下全局无饥饿、严格35ms尾延迟或全局资源最优。实验未使用形式化求解器或在线AI，复现不需要外部模型服务。', '', '## 相关工作与有效性边界', '', '[Sarathi-Serve](https://arxiv.org/abs/2403.02310)研究分块prefill与decode共批的吞吐/时延权衡；[P-PAS](https://arxiv.org/abs/2608.15171)已有压力驱动动态token预算。因此不把动态预算思想宣称为本项目首创，贡献是可审计实现、因果反馈、多负载与跨层实测。模型、GPU、负载不同，不将论文倍数与本机数字直接比较。', '', '共享机器仍可能有CPU、内存、PCIe竞争；5秒GPU遥测和前后基线不能提供独占保证。一次与本项目NUMA校准重叠的先导基线已整组排除，正式GPU实验串行。NUMA亲和性只改变自身服务，未写全局配置；实际页位置以numa_maps为准。驱动RmProfilingAdminOnly=1，未取得SM/DRAM计数器；GPU活动trace与CUDA event不冒称硬件PMU数据。', '', '原始/中间数据来源：']
for k, v in combined['sources'].items():
    lines.append('- ' + k + ': `' + v + '`')
_artifacts.write_text(a.output / 'REPORT.md', '\n'.join(lines) + '\n')
print('Wrote', a.output)
