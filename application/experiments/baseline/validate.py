"""Check measured workload integrity, not model answer quality."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import argparse
import json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('run_dir', type=Path)
args = parser.parse_args()
expected = json.loads(_artifacts.read_text(args.run_dir / 'measured-requests.json'))
checks = []
for rate in (1, 2, 4):
    for repeat in (1, 2, 3):
        path = args.run_dir / f'rate-{rate}_rep-{repeat}.json'
        issues = []
        if not _artifacts.exists(path):
            issues.append('missing result')
        else:
            data = json.loads(_artifacts.read_text(path))
            n = len(expected['requests'])
            if data['completed'] != n:
                issues.append('not all requests completed')
            if len(data['errors']) != n or any(data['errors']):
                issues.append('request count mismatch or errors')
            for key in ('total_input_tokens', 'total_output_tokens'):
                if data[key] != expected[key]:
                    issues.append(key + ' mismatch')
            for key, reference in (('input_lens', 'input_tokens'), ('output_lens', 'reference_output_tokens')):
                if data[key] != [x[reference] for x in expected['requests']]:
                    issues.append(key + ' sequence mismatch')
        checks.append({'file': path.name, 'passed': not issues, 'issues': issues})
report = {'all_passed': all((x['passed'] for x in checks)), 'checks': checks, 'scope': 'request counts, errors, input/output token totals and per-request lengths; not answer quality or isolation proof'}
_artifacts.write_text(args.run_dir / 'validation.json', json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
raise SystemExit(0 if report['all_passed'] else 1)
