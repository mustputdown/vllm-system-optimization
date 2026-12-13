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
phases = list(dict.fromkeys((x['phase'] for x in rows)))
workloads = list(dict.fromkeys((x['workload'] for x in rows)))
fig, axes = plt.subplots(2, len(workloads), figsize=(15, 8))
for i, name in enumerate(workloads):
    values = [x for x in rows if x['workload'] == name]
    for axis, key, label in [(axes[0, i], 'output_token_throughput', 'Output token/s'), (axes[1, i], 'p95_tpot_ms', 'Request TPOT p95 (ms)')]:
        axis.bar([x['phase'] for x in values], [x[key] for x in values], yerr=[x[key + '_std'] or 0 for x in values], capsize=3)
        axis.set_title(name)
        axis.set_ylabel(label)
        axis.tick_params(axis='x', labelrotation=45)
        axis.grid(axis='y', alpha=0.2)
fig.suptitle('Fixed work across workloads; error bars: standard deviation across two runs')
fig.tight_layout()
fig.savefig(_artifacts.output_file(run / 'multi-workload-comparison.png'), dpi=160)
plt.close(fig)
