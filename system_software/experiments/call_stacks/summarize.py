"""Keep process denominators and sample limitations explicit."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
run = Path(sys.argv[1])
processes = defaultdict(Counter)
functions = Counter()
for line in _artifacts.read_text(run / 'stacks.folded').splitlines():
    if not line.strip() or line.startswith('#'):
        continue
    stack, n = line.rsplit(' ', 1)
    n = int(n)
    frames = stack.split(';')
    process = [x for x in frames if x.startswith('process ')][-1]
    pid = re.match('process (\\d+)', process).group(1)
    processes[pid]['observations'] += n
    if 'gpu_model_runner.py:1733)' in frames[-1]:
        processes[pid]['sync_leaf_observations'] += n
    for fn in set((re.sub(':\\d+\\)$', ')', x) for x in frames if not x.startswith(('process ', 'thread ')))):
        functions[fn] += n
metrics = json.loads(_artifacts.read_text(run / 'service-metrics.json'))
gate = float(_artifacts.read_text(run / 'capture.gate'))
window = [x for x in metrics if gate <= x['time'] <= gate + 20]
d = json.loads(_artifacts.read_text(run / 'diagnostic.json'))
lengths = {x['id']: x for x in json.loads(_artifacts.read_text(Path('data/prepared/sharegpt/lengths.json')))}
import random
ordered = json.loads(_artifacts.read_text(Path('data/prepared/sharegpt/sharegpt_baseline.json')))
random.Random(20261209).shuffle(ordered)
expected = [lengths[x['id']] for x in ordered]
checks = {'completed': d['completed'] == 512, 'errors': not any(d['errors']), 'input_lens': d['input_lens'] == [x['input_tokens'] for x in expected], 'output_lens': d['output_lens'] == [x['reference_output_tokens'] for x in expected]}
summary = {'by_process': {p: dict(c) for p, c in processes.items()}, 'function_inclusive_observations': functions.most_common(), 'capture_window_running_min_max': [min((x['num_requests_running'] for x in window)), max((x['num_requests_running'] for x in window))], 'capture_window_waiting_max': max((x['num_requests_waiting'] for x in window)), 'preemptions_counter_min_max': [min((x['num_preemptions_total'] for x in metrics)), max((x['num_preemptions_total'] for x in metrics))], 'workload_checks': checks, 'tracer_log': _artifacts.read_text(run / 'tracer.log'), 'data_sha256': hashlib.sha256(_artifacts.read_bytes(Path('data/prepared/sharegpt/sharegpt_baseline.json'))).hexdigest()}
assert all(checks.values())
_artifacts.write_text(run / 'evidence.json', json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != 'function_inclusive_observations'}, indent=2))
print('Relevant function observations:')
for fn, n in functions.most_common():
    if any((x in fn for x in ['_prepare_inputs (', 'schedule (', 'process_outputs (', 'detokenizer.py', 'model_dump_json ('])):
        print(n, fn)
