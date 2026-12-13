from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import source_check
import collections, gzip, hashlib, json, os, statistics, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from microarchitecture.experiments.decode_profile.analyze import category, union_length
run = Path(sys.argv[1])
out = _artifacts.analysis_directory(run)
_artifacts.mkdir(out, parents=True, exist_ok=True)
subprocess.run([sys.executable, str(Path(__file__).with_name('analyze.py')), str(run)], check=True)
agg = json.loads(_artifacts.read_text(run / 'aggregate.json'))
keys = ['output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms']
comparison = []
for name in json.loads(_artifacts.read_text(run / 'plan.json'))['workloads']:
    base = [x for x in agg if x['phase'].startswith('baseline_') and x['workload'] == name]
    candidate = next((x for x in agg if x['phase'] == 'bf16_tuned' and x['workload'] == name))
    b = {k: statistics.mean((x[k] for x in base)) for k in keys}
    comparison.append({'workload': name, 'baseline': b, 'tuned': {k: candidate[k] for k in keys}, 'relative': {k: candidate[k] / b[k] - 1 for k in keys}})
quality = {name: json.loads(_artifacts.read_text(run / name / 'gsm8k.json')) for name in ['baseline_before', 'bf16_tuned', 'baseline_after']}
a = np.array([x['correct'] for x in quality['baseline_before']['requests']], dtype=float)
b = np.array([x['correct'] for x in quality['baseline_after']['requests']], dtype=float)
c = np.array([x['correct'] for x in quality['bf16_tuned']['requests']], dtype=float)
rng = np.random.default_rng(20261212)
diff = c - (a + b) / 2
boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)]
qsummary = {name: {k: d[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes']} for name, d in quality.items()}
qdiff = {'delta_accuracy': float(diff.mean()), 'paired_question_bootstrap_95': list(map(float, np.percentile(boots, [2.5, 97.5]))), 'note': 'Conditioned on these outputs; does not cover all run-to-run batching variation. Includes zero does not prove exact equality.'}
coverage = []
table = json.loads(_artifacts.read_text(run / 'bf16_cublaslt/tuning.json'))
entries = table['entries']
for phase in ['baseline_before', 'bf16_tuned', 'baseline_after']:
    steps = [json.loads(x) for x in _artifacts.read_text(run / phase / 'scheduler-steps.jsonl').splitlines()]
    for f in sorted(_artifacts.glob_files(run / phase, 'sharegpt512-rep*.json')):
        d = json.loads(_artifacts.read_text(f))
        s = [x for x in steps if d['window_start'] <= x['wall_time'] <= d['window_end'] and x['total_tokens'] > 0]

        def padded(n):
            return n if n > 512 or n in [1, 2, 4] else 4 if n == 3 else (n + 7) // 8 * 8
        hist = collections.Counter((padded(x['total_tokens']) for x in s))
        hits = sum((v for m, v in hist.items() if f'{m},37888,3584' in entries))
        coverage.append({'phase': phase, 'file': f.name, 'logged_steps': len(s), 'estimated_up_hits': hits, 'estimated_fraction': hits / len(s), 'note': 'Estimated from scheduler tokens and capture padding, not hardware counter; buffered final steps can be missing.', 'histogram': dict(hist)})
controlled = {}
traces = []
diagnosis = None
if _artifacts.exists(run / 'diagnosis.json'):
    diagnosis = Path(json.loads(_artifacts.read_text(run / 'diagnosis.json'))['path'])
    for phase in ['baseline', 'tuned', 'baseline_restore']:
        values = [json.loads(_artifacts.read_text(x)) for x in sorted(_artifacts.glob_files(diagnosis / phase, 'performance-*.json'))]
        controlled[phase] = {'repeats': len(values), 'output_token_throughput': statistics.mean((x['output_token_throughput'] for x in values)), 'output_token_throughput_std': statistics.stdev((x['output_token_throughput'] for x in values)), 'mean_tpot_ms': statistics.mean((statistics.mean((r['tpot_s'] for r in x['requests'])) * 1000 for x in values)), 'all_tokens_validated': all((len(x['requests']) == 128 and all((r['usage']['completion_tokens'] == 384 and r['usage']['prompt_tokens'] == 256 for r in x['requests'])) for x in values))}
    for phase in ['baseline', 'tuned']:
        for f in _artifacts.glob_files(diagnosis / phase / 'traces', '*.json.gz'):
            with gzip.open(_artifacts.artifact_file(f), 'rt') as src:
                d = json.load(src)
            kernels = [x for x in d['traceEvents'] if x.get('cat') == 'kernel' and x.get('dur', 0) > 0]
            groups = collections.Counter()
            names = collections.defaultdict(lambda: {'count': 0, 'duration_us': 0.0})
            for x in kernels:
                groups[category(x['name'])] += x['dur']
                names[x['name']]['count'] += 1
                names[x['name']]['duration_us'] += x['dur']
            start = min((x['ts'] for x in kernels))
            end = max((x['ts'] + x['dur'] for x in kernels))
            busy, _ = union_length([(x['ts'], x['ts'] + x['dur']) for x in kernels])
            traces.append({'phase': phase, 'kernel_count': len(kernels), 'kernel_span_ms': (end - start) / 1000, 'busy_fraction': busy / (end - start), 'category_share': {k: v / sum(groups.values()) for k, v in groups.items()}, 'kernels': dict(names)})
    cb = (controlled['baseline']['output_token_throughput'] + controlled['baseline_restore']['output_token_throughput']) / 2
    ct = (controlled['baseline']['mean_tpot_ms'] + controlled['baseline_restore']['mean_tpot_ms']) / 2
    controlled['comparison'] = {'throughput_change': controlled['tuned']['output_token_throughput'] / cb - 1, 'mean_tpot_change': controlled['tuned']['mean_tpot_ms'] / ct - 1, 'development_followup': True, 'note': 'Chosen after coverage diagnosis; does not replace primary mixed workload result.'}
manifest = json.loads(_artifacts.read_text(ROOT / 'application/experiments/source_bf16_gemm/source-manifest.json'))
unchanged = source_check(run, 'installed_source_unchanged', lambda: hashlib.sha256(_artifacts.read_bytes(Path(manifest['source']))).hexdigest() == manifest['baseline_sha256'])
assert unchanged
summary = {'sources': {'formal': str(run), 'diagnosis': str(diagnosis)}, 'precision': table['environment'], 'comparison': comparison, 'quality': qsummary, 'quality_difference': qdiff, 'coverage': coverage, 'controlled': controlled, 'traces': traces, 'installed_source_unchanged': unchanged}
_artifacts.write_text(out / 'summary.json', json.dumps(summary, indent=2))
lines = ['# 保持BF16精度的GPU矩阵路径研究', '', '## 问题与方法', '', '当前GPU活动主要在线性矩阵路径。原版实际调用F.linear；先分离真实权重形状、库/布局与中间归约精度，再以精度约束筛选cuBLASLt算法并接入vLLM源码。没有FP8/INT8、权重近似、输出长度或调度预算变更。候选根据实际矩阵M/N/K查冻结表，未知形状回退原版，不依据数据集名称或未来输出。', '', '实际3/5/7层三权重轮换、213组形状；FP32 compute，只允许NONE/COMPUTE_TYPE归约。5次配对计时门禁后选30组，在9/11/13/17/19/23层六权重轮换验证，不修改验证结果中的表项；编译与CUDA Graph输出检查通过。部分离线条目未在独立验证中保持收益，故以服务实测为准。', '', '## 无profiler服务结果', '', '各组逐轮分位数的均值，不是合并请求后的分位数。', '', '|负载|原版token/s|候选token/s|吞吐变化|TTFT p95变化|TPOT p95变化|E2E p95变化|', '|---|---:|---:|---:|---:|---:|---:|']
for x in comparison:
    r = x['relative']
    lines.append(f"|{x['workload']}|{x['baseline'][keys[0]]:.1f}|{x['tuned'][keys[0]]:.1f}|{r[keys[0]]:+.2%}|{r[keys[1]]:+.2%}|{r[keys[2]]:+.2%}|{r[keys[3]]:+.2%}|")
lines += ['', '原版2轮→候选3轮→恢复2轮，保持相同请求与固定到达时刻；完整ShareGPT每轮106457输入/118431输出token。预设主负载收益门禁为吞吐≥3%，次负载退化不超过2%。GPU共享环境的前后漂移仍需考虑，不能靠某一次局部最快值判定通过。', '', '## 完整GSM8K与数值精度', '', '|阶段|正确/1319|准确率|格式失败|截断|', '|---|---:|---:|---:|---:|']
for name, d in qsummary.items():
    lines.append(f"|{name}|{d['correct']}|{d['accuracy']:.2%}|{d['format_failures']}|{d['length_finishes']}|")
lo, hi = qdiff['paired_question_bootstrap_95']
lines += ['', f"相对前后基线逐题均值，准确率差{100 * qdiff['delta_accuracy']:+.2f}个百分点，题目配对bootstrap95%区间[{100 * lo:.2f}, {100 * hi:.2f}]。区间含零不证明严格无损。BF16位宽与FP32归约约束是计算规格，任务准确率与生成文本另外报告，不能混称位级相同。"]
lines += ['', '## 命中覆盖与受控诊断', '', '混合负载的动态矩阵形状不等于固定M128；按调度日志/图捕获padding估算，命中比例见summary.json。未命中的矩阵走原版；日志最后缓冲尾部可能不完整，估算不是硬件计数器。']
if controlled:
    lines += ['', '|128并发阶段|轮数|输出token/s|请求平均TPOT ms|', '|---|---:|---:|---:|']
    for name in ['baseline', 'tuned', 'baseline_restore']:
        d = controlled[name]
        lines.append(f"|{name}|{d['repeats']}|{d['output_token_throughput']:.1f}|{d['mean_tpot_ms']:.3f}|")
    d = controlled['comparison']
    lines += ['', f"相对前后基线，吞吐{d['throughput_change']:+.2%}，平均TPOT{d['mean_tpot_change']:+.2%}。该追加负载是在看到混合负载覆盖不足后提出的解释性实验，不替代主负载结论。仅performance-*.json无profiler轮次用于此表；profile.json与trace只作机制诊断。"]
lines += ['', '## 形式化讨论、相关实现与边界', '', '数学目标Y=XWᵀ不变；权重和激活存储BF16，新增算法compute32F且中间split-K仅NONE/COMPUTE_TYPE，输出仍BF16。缓存匹配库版本/型号、形状/连续性/256字节对齐；未知条件回退，独立stream workspace、host提交锁保护复用。假设为单GPU推理；不证明任意并发模式或全部模型等价，也不声称完整机器检查证明。', '', '[cuBLAS12.8 API](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html)定义了不同split-K中间归约类型与算法复用接口；[PyTorch2.7数值说明](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html)讨论了归约截断与浮点非结合性。本项目是对本版本默认路径的精度约束和离线算法分派扩展，不宣称发明新矩阵乘算法或首次提出autotuning。', '', 'SM/DRAM硬件计数器受权限限制，未采集；kernel区间覆盖率不是SM利用率。全程未锁GPU时钟、修改驱动/系统权限或共享安装。启动、预热、在线质量与profile不计入正式性能。完整性能/准确率原文、CPU与GPU遥测、源码快照、版本和矩阵算法表均在来源目录。']
_artifacts.write_text(out / 'REPORT.md', '\n'.join(lines) + '\n')
print(out)
