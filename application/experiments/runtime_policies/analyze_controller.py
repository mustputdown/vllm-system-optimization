"""Diagnose the online model using serving-only measured steps, not new tuning."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
from pathlib import Path
import sys
import numpy as np
run = Path(sys.argv[1])
results = []
for phase in json.loads(_artifacts.read_text(run / 'plan.json'))['phases']:
    if not phase.get('adaptive'):
        continue
    folder = run / phase['name']
    all_steps = [json.loads(line) for line in _artifacts.read_text(folder / 'scheduler-steps.jsonl').splitlines()]
    for path in sorted(_artifacts.glob_files(folder, '*-rep*.json')):
        d = json.loads(_artifacts.read_text(path))
        steps = [x for x in all_steps if d['window_start'] <= x['wall_time'] <= d['window_end'] and x['prefill_tokens'] > 0]
        if not steps:
            continue
        pred = np.array([x['decode_ms_estimate'] + x['prefill_ms_per_token_estimate'] * x['prefill_tokens'] for x in steps])
        observed = np.array([x['step_ms'] for x in steps])
        results.append({'phase': phase['name'], 'workload': d['workload'], 'repeat': d['repeat'], 'mixed_or_prefill_steps': len(steps), 'mae_ms': float(np.abs(pred - observed).mean()), 'p95_abs_error_ms': float(np.percentile(np.abs(pred - observed), 95)), 'bias_ms_pred_minus_observed': float((pred - observed).mean()), 'actual_p95_step_ms': float(np.percentile(observed, 95)), 'pressure_steps': sum((bool(x.get('pressure_active', True)) for x in steps)), 'notes': 'CPU elapsed schedule+model+update, not isolated GPU kernel time. Last buffered tail may be missing after process termination.'})
_artifacts.write_text(run / 'controller-model-diagnostics.json', json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
