from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
from pathlib import Path
import statistics
import sys
import numpy as np
run = Path(sys.argv[1])
rows = json.loads(_artifacts.read_text(run / 'aggregate.json'))
q = {name: json.loads(_artifacts.read_text(run / name / 'gsm8k.json')) for name in ['fp8_tensor', 'fp8_channel', 'bf16_restore']}
rng = np.random.default_rng(20261210)
pairs = {}
for name in ['fp8_tensor', 'fp8_channel']:
    for reference in ['bf16_restore'] if name == 'fp8_tensor' else ['bf16_restore', 'fp8_tensor']:
        x = np.array([r['correct'] for r in q[name]['requests']], dtype=np.int8) - np.array([r['correct'] for r in q[reference]['requests']], dtype=np.int8)
        bootstrap = [rng.choice(x, len(x), replace=True).mean() for _ in range(10000)]
        pairs[name + ' vs ' + reference] = {'delta_accuracy': float(x.mean()), 'paired_bootstrap_95': list(map(float, np.percentile(bootstrap, [2.5, 97.5])))}
summary = {'quality': {name: {k: d[k] for k in ['n', 'correct', 'accuracy', 'format_failures', 'length_finishes', 'duration_s', 'output_tokens', 'output_token_throughput']} for name, d in q.items()}, 'quality_pairs': pairs, 'performance': rows}
_artifacts.write_text(run / 'channel-summary.json', json.dumps(summary, indent=2))
lines = ['# FP8逐通道源码验证', '', '## 实际质量', '', '|实现|正确/1319|准确率|格式失败|截断|', '|---|---:|---:|---:|---:|']
for name, d in q.items():
    lines.append(f"|{name}|{d['correct']}|{d['accuracy']:.2%}|{d['format_failures']}|{d['length_finishes']}|")
lines += ['', '同题配对bootstrap10000次；不以未显著下降证明严格无损。']
for label, d in pairs.items():
    lo, hi = d['paired_bootstrap_95']
    lines.append(f"- {label}: {100 * d['delta_accuracy']:+.2f} pp, 95% [{100 * lo:.2f}, {100 * hi:.2f}] pp")
lines += ['', '## 固定工作量性能', '', '|实现|负载|token/s|TTFT p95 ms|TPOT p95 ms|E2E p95 ms|抢占/轮|', '|---|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"|{r['phase']}|{r['workload']}|{r['output_token_throughput']:.1f}|{r['p95_ttft_ms']:.1f}|{r['p95_tpot_ms']:.2f}|{r['p95_e2e_ms']:.0f}|{r['preemptions']:.1f}|")
lines += ['', '逐通道与逐张量使用相同FP8存储位宽、动态逐token激活量化及CUTLASS融合scaled GEMM，差别是权重scale粒度。它不是无损替换，也不是把所有收益归于新增源码：FP8相对BF16收益多数来自上游FP8 kernel；新增源码的贡献应看逐通道相对逐张量的质量/性能。', '', '性能各两轮，质量1319题/实现独立窗口。前基线为reference.json显式引用的同卡numa_restore，后基线为本组bf16_restore；前基线不重复计为新测量。更大的FP8 KV池需和抢占计数一起看，不能将无抢占情况下的kernel收益解释为解除KV不足。', '', 'GPU验证用实际三层MLP down权重轮换，随机输入只检验scale形状、数值误差和kernel机制，不替代任务质量；所有共享源码与模型权重未修改。']
_artifacts.write_text(run / 'CHANNEL_RESULTS.md', '\n'.join(lines) + '\n')
print('\n'.join(lines))
