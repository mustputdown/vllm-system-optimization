"""Scientific artifact from completed service measurements only."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json, os, sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/system-optimizer-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = Path(sys.argv[1])
data = json.loads(_artifacts.read_text(out / 'summary.json'))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
rows = data['comparison']
names = [r['workload'] for r in rows]
v = [100 * r['relative']['output_token_throughput'] for r in rows]
axes[0].bar(names, v, color=['#4477aa' if n.startswith('share') else '#228833' for n in names])
axes[0].axhline(0, color='black', lw=0.7)
axes[0].axhline(3, color='#bb5555', ls='--', lw=0.9, label='Primary gate: +3%')
axes[0].set_ylabel('End-to-end throughput change (%)')
axes[0].set_title('Fusion vs original, before/after controls')
axes[0].tick_params(axis='x', rotation=20)
axes[0].legend(fontsize=8)
axes[0].set_ylim(min(-0.6, min(v) - max(0.35, abs(min(v)) * 0.15)), max(3.5, max(v) + 0.4))
for i, value in enumerate(v):
    axes[0].annotate(f'{value:+.2f}%', (i, value), xytext=(0, 5 if value >= 0 else -14), textcoords='offset points', ha='center', fontsize=9)
for i, r in enumerate([r for r in rows if r['workload'] in ('decode32', 'decode64')]):
    raw = r['raw_tps']
    b = raw['baseline_before']
    c = raw['candidate']
    a = raw['baseline_after']
    series = b + c + a
    ref = sum(b + a) / len(b + a)
    axes[1].plot(range(1, len(series) + 1), [100 * (t / ref - 1) for t in series], marker='o', label=r['workload'])
axes[1].axvspan(2.5, 5.5, color='#ddcc77', alpha=0.25, label='Candidate windows')
axes[1].axhline(0, color='black', lw=0.7)
axes[1].set_xticks(range(1, 8))
axes[1].set_xlabel('Sequential unprofiled run')
axes[1].set_ylabel('Throughput vs mean controls (%)')
axes[1].set_title('Raw repeats; shared fixed workload')
axes[1].legend(fontsize=8)
fig.suptitle('Qwen2.5-7B BF16 / RTX 4090 / vLLM 0.10.1', fontsize=12)
fig.savefig(_artifacts.output_file(out / 'results.png'), dpi=170)
fig.savefig(_artifacts.output_file(out / 'results.svg'))
plt.close(fig)
