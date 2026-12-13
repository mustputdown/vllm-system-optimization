"""Audit differential evidence and dynamic-batch output reproducibility."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
run = p.parse_args().run
unit = json.loads(_artifacts.read_text(run / 'unit-results.json'))
reference = json.loads(_artifacts.read_text(run / 'baseline_before/rate-16_rep-1.json'))['generated_texts']
agreement = []
for phase in ['baseline_before', 'source_fastpath', 'baseline_after']:
    for repeat in [1, 2]:
        values = json.loads(_artifacts.read_text(run / phase / f'rate-16_rep-{repeat}.json'))['generated_texts']
        agreement.append({'phase': phase, 'repeat': repeat, 'n': len(reference), 'exact_matches': sum((x == y for x, y in zip(reference, values)))})
timings = []
for batch in (1, 32, 128):
    values = {x['variant']: x['mean_ms'] for x in unit['timings'] if x['dtype'] == 'torch.bfloat16' and x['vocab'] == 152064 and (x['batch'] == batch)}
    timings.append({'batch': batch, **values, 'local_speedup': values['baseline'] / values['patched']})
record = {'checks': len(unit['checks']), 'all_passed': all((x['passed'] for x in unit['checks'])), 'bf16_vocab152064_sampler_timings': timings, 'text_agreement': agreement, 'interpretation': 'Same-logits GPU differential tests establish local equivalence. Dynamic-batch full texts differ even among unchanged baselines, so do not claim full-run bitwise reproducibility or blame every text change on this patch.'}
_artifacts.write_text(run / 'source-audit.json', json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
