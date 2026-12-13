from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
os.environ.setdefault('MPLCONFIGDIR', str(_artifacts.analysis_directory(out) / '.matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
s = json.loads(_artifacts.read_text(out / 'summary.json'))
names = [x['workload'] for x in s['comparison']]
values = [100 * x['relative']['output_token_throughput'] for x in s['comparison']]
if s['controlled']:
    names += ['decode128*']
    values += [100 * s['controlled']['comparison']['throughput_change']]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].bar(names, values, color=['#738ba5'] * 4 + ['#388d76'])
axes[0].axhline(0, color='black', lw=0.8)
for i, v in enumerate(values):
    axes[0].text(i, v + 0.04, f'{v:+.2f}%', ha='center', fontsize=9)
axes[0].set_ylabel('Output throughput change vs before/after baseline (%)')
axes[0].tick_params(axis='x', labelrotation=22)
axes[0].set_ylim(-0.15, max(values) + 0.6)
axes[0].grid(axis='y', alpha=0.2)
if s['sources'].get('diagnosis') and s['sources']['diagnosis'] != 'None':
    root = Path(s['sources']['diagnosis'])
    for i, name in enumerate(['baseline', 'tuned', 'baseline_restore']):
        vals = [json.loads(_artifacts.read_text(f))['output_token_throughput'] for f in sorted(_artifacts.glob_files(root / name, 'performance-*.json'))]
        axes[1].scatter([i + (j - (len(vals) - 1) / 2) * 0.06 for j in range(len(vals))], vals, color='#388d76' if name == 'tuned' else '#738ba5', s=50)
        axes[1].plot([i - 0.15, i + 0.15], [sum(vals) / len(vals)] * 2, color='black', lw=1)
    axes[1].set_xticks(range(3), ['Before (2 runs)', 'Tuned (3 runs)', 'Restore (2 runs)'])
    axes[1].set_ylabel('Unprofiled decode128 output token/s')
    axes[1].grid(axis='y', alpha=0.2)
fig.suptitle('BF16 matrix algorithm dispatch: end-to-end results')
fig.text(0.5, 0.01, '* Added controlled workload after coverage diagnosis; does not replace the primary mixed workload or prove universal gains.', ha='center', fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(_artifacts.output_file(out / 'results.png'), dpi=180)
fig.savefig(_artifacts.output_file(out / 'results.svg'))
plt.close(fig)
