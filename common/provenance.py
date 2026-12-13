"""Record dependency hashes and explicit source verification evidence."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def record_source_hashes(destination, sources=()):
    """Record source hashes without duplicating source trees in measurement data."""
    destination = Path(destination)
    sources = sorted(set([*ROOT.joinpath('common').glob('*.py'), *sources]))
    output = destination / 'source-hashes.json'
    previous = json.loads(_artifacts.read_text(output)) if _artifacts.exists(output) else []
    manifest = {entry['source']: entry for entry in previous}
    for source in sources:
        relative = str(source.relative_to(ROOT))
        manifest[relative] = {'source': relative, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    _artifacts.write_text(output, json.dumps([manifest[k] for k in sorted(manifest)], indent=2) + '\n')


def source_check(run, name, verify):
    """Use the run's recorded check, or verify a newly captured source snapshot."""
    destination = _artifacts.analysis_directory(run) / 'source-checks.json'
    record = json.loads(destination.read_text()) if destination.exists() else {'origin': 'verified against measurement-time source hashes', 'checks': {}}
    if name not in record['checks']:
        record['checks'][name] = verify()
        _artifacts.mkdir(destination.parent, parents=True, exist_ok=True)
        destination.write_text(json.dumps(record, indent=2) + '\n')
    return record['checks'][name]


def source_hash_matches(run, source):
    """Verify a current dependency against the measurement-time hash manifest."""
    source = Path(source)
    entries = json.loads(_artifacts.read_text(Path(run) / 'source-hashes.json'))
    relative = str(source.relative_to(ROOT))
    expected = next(item['sha256'] for item in entries if item['source'] == relative)
    return hashlib.sha256(source.read_bytes()).hexdigest() == expected
