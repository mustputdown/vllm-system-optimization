"""Launch resource metadata from CUPTI/Kineto; no hardware counter claims."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import collections, gzip, json, sys
from pathlib import Path
run = Path(sys.argv[1])
summary = []
for phase in ['baseline', 'tuned']:
    for path in _artifacts.glob_files(run / phase / 'traces', '*.json.gz'):
        with gzip.open(_artifacts.artifact_file(path), 'rt') as f:
            trace = json.load(f)
        buckets = {}
        for event in trace['traceEvents']:
            if event.get('cat') != 'kernel' or event.get('dur', 0) <= 0:
                continue
            args = event.get('args', {})
            resource = {k: v for k, v in args.items() if any((s in k.lower() for s in ['grid', 'block', 'register', 'shared', 'occupancy', 'warps']))}
            key = json.dumps([event['name'], resource], sort_keys=True)
            if key not in buckets:
                buckets[key] = {'name': event['name'], 'resources': resource, 'count': 0, 'duration_us': 0.0}
            b = buckets[key]
            b['count'] += 1
            b['duration_us'] += event['dur']
        rows = sorted(buckets.values(), key=lambda r: r['duration_us'], reverse=True)
        for row in rows:
            row['mean_us'] = row['duration_us'] / row['count']
        summary.append({'phase': phase, 'device_properties': trace.get('deviceProperties'), 'kernels': rows, 'note': 'Register/shared memory/grid are launch metadata. Any estimated occupancy is an estimate, not measured SM/DRAM PMU utilization.'})
_artifacts.write_text(run / 'launch-resources.json', json.dumps(summary, indent=2))
for phase in summary:
    print(phase['phase'])
    for row in phase['kernels'][:6]:
        print(row['count'], round(row['mean_us'], 3), row['resources'], row['name'][:200])
