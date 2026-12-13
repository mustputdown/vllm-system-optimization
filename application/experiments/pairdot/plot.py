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
names = ['sharegpt512', 'decode1', 'decode32', 'decode64']
phases = ['lt_only', 'pairdot_only', 'combined']
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
colors = ['#4477aa', '#228833', '#cc6677']
for ax, key, label in zip(axes, ['output_token_throughput', 'p95_tpot_ms'], ['Throughput change (%)', 'TPOT p95 change (%)']):
    for i, (phase, color) in enumerate(zip(phases, colors)):
        values = [next((r for r in data['comparisons'] if r['phase'] == phase and r['workload'] == name))['relative'][key] * 100 for name in names]
        ax.bar([j + (i - 1) * 0.25 for j in range(4)], values, width=0.24, label=phase, color=color)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_xticks(range(4), names, rotation=15)
    ax.set_ylabel(label)
    ax.legend(fontsize=8)
axes[0].axhline(3, color='#888888', ls='--', lw=0.8)
axes[0].set_title('Throughput; primary gate +3%')
axes[1].set_title('Token latency; lower is better')
fig.suptitle('Qwen2.5-7B BF16: four-way service ablation')
fig.savefig(_artifacts.output_file(out / 'results.png'), dpi=170)
fig.savefig(_artifacts.output_file(out / 'results.svg'))
plt.close(fig)
