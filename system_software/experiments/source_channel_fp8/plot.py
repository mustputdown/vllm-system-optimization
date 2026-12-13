from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
import os
from pathlib import Path
import sys
run = Path(sys.argv[1])
os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(run) / '.matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows = json.loads(_artifacts.read_text(run / 'aggregate.json'))
q = json.loads(_artifacts.read_text(run / 'channel-summary.json'))['quality']
phases = ['bf16_restore', 'fp8_tensor', 'fp8_channel']
names = ['sharegpt128', 'decode64', 'phase_shift96']
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
colors = ['#5c718f', '#d69b36', '#39977d']
for i, phase in enumerate(phases):
    values = []
    for name in names:
        base = next((x for x in rows if x['phase'] == 'bf16_restore' and x['workload'] == name))
        row = next((x for x in rows if x['phase'] == phase and x['workload'] == name))
        values.append(row['output_token_throughput'] / base['output_token_throughput'])
    axes[0].bar([j + (i - 1) * 0.25 for j in range(3)], values, 0.25, label=phase, color=colors[i])
axes[0].set_xticks(range(3), names)
axes[0].set_ylabel('Fixed-work throughput / BF16 restoration')
axes[0].legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3)
axes[0].grid(axis='y', alpha=0.2)
for i, phase in enumerate(phases):
    d = q[phase]
    axes[1].bar(i, d['accuracy'] * 100, color=colors[i])
    axes[1].text(i, d['accuracy'] * 100 + 0.1, f"{d['correct']}/{d['n']}", ha='center')
axes[1].set_xticks(range(3), phases)
axes[1].set_ylabel('Full GSM8K accuracy (%)')
axes[1].set_ylim(0, 100)
axes[1].grid(axis='y', alpha=0.2)
fig.suptitle('Same GPU, unchanged token work; quality evaluated in separate windows')
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(_artifacts.output_file(run / 'precision-source-comparison.png'), dpi=180)
fig.savefig(_artifacts.output_file(run / 'precision-source-comparison.svg'))
plt.close(fig)
