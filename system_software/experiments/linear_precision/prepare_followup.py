"""Point the W8A16 follow-up at a completed same-card reference run."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('reference', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
assert json.loads(_artifacts.read_text(a.reference / 'status.json'))['status'] == 'completed'
plan = json.loads(_artifacts.read_text(Path(__file__).with_name('plan_weight_only.json')))
plan['reference_run'] = str(a.reference.resolve())
_artifacts.write_text(a.output, json.dumps(plan, indent=2) + '\n')
print('Reference GPU:', json.loads(_artifacts.read_text(a.reference / 'environment.json'))['gpu'])
