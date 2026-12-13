"""Aggregate repeated measurements without changing the per-window metric definition."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import csv
import json
import statistics
METRICS = ('output_token_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2e_ms', 'preemptions')

def aggregate(rows):
    """Return means and sample standard deviations in phase/workload order."""
    groups = []
    for phase in dict.fromkeys((row['phase'] for row in rows)):
        for workload in dict.fromkeys((row['workload'] for row in rows)):
            values = [row for row in rows if row['phase'] == phase and row['workload'] == workload]
            if not values:
                continue
            group = {'phase': phase, 'workload': workload, 'repeats': len(values)}
            for key in METRICS:
                samples = [row[key] for row in values]
                group[key] = statistics.mean(samples)
                group[key + '_std'] = statistics.stdev(samples) if len(samples) > 1 else None
            groups.append(group)
    return groups

def write_aggregates(run, rows):
    """Write the existing CSV/JSON formats for a nonempty set of measurements."""
    if not rows:
        raise ValueError('No completed measurement windows to analyze')
    groups = aggregate(rows)
    for name, values in (('summary.csv', rows), ('aggregate.csv', groups)):
        with _artifacts.open_file(run / name, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    _artifacts.write_text(run / 'aggregate.json', json.dumps(groups, indent=2))
    return groups


class AnalysisInputs:
    """Read one run's measurements and record hashes for its analysis products."""

    def __init__(self, run):
        from pathlib import Path
        self.run = _artifacts.run_directory(Path(run))
        self.raw = self.run / 'raw'
        self.sources = []

    def read_text(self, relative):
        import hashlib
        path = self.raw / relative
        value = path.read_bytes()
        self.sources.append({'path': relative, 'sha256': hashlib.sha256(value).hexdigest()})
        return value.decode('utf-8')

    def read(self, relative):
        return json.loads(self.read_text(relative))

    def write(self, relative, value):
        destination = self.run / 'analysis' / relative
        _artifacts.write_text(destination, json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        manifest = self.run / 'analysis' / 'input-sources.json'
        entries = json.loads(manifest.read_text()) if manifest.exists() else {}
        entries[relative] = self.sources.copy()
        _artifacts.write_text(manifest, json.dumps(entries, ensure_ascii=False, indent=2) + '\n')
