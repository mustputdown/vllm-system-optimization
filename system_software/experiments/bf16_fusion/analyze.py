"""Read only the selected service's generated Triton cache and window times."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime, hashlib, json, re, sys
from pathlib import Path
run = Path(sys.argv[1]).resolve()
phase = run / 'bf16_fusion'
text = _artifacts.read_text(phase / 'server.log')
matches = re.findall('Using cache directory: (\\S+)/backbone', text)
assert matches, 'No service-owned compiler cache recorded'
cache = Path(matches[-1]) / 'triton_cache'
windows = [json.loads(_artifacts.read_text(p)) for p in _artifacts.glob_files(phase, '*-rep*.json')]
rows = []
for p in _artifacts.glob_files(cache, '*/activation_kernel.ttir'):
    src = _artifacts.read_text(p)
    line = next((s for s in src.splitlines() if 'tt.func public' in s))
    runtime = '%arg2: i32' in line
    constants = [int(v) for v in re.findall('arith.constant dense<(\\d+)> : tensor<1024xi32>', src)]
    totals = [v for v in constants if v > 37888 and v % 18944 == 0]
    stamp = _artifacts.stat(p).st_mtime
    rows.append({'file': str(p), 'sha256': hashlib.sha256(_artifacts.read_bytes(p)).hexdigest(), 'mtime': stamp, 'runtime_total': runtime, 'inferred_m': max(totals) // 18944 if totals else None, 'created_in_performance_windows': [f"{d['workload']}-rep{d['repeat']}" for d in windows if d['window_start'] <= stamp <= d['window_end']]})
data = {'cache': str(cache), 'variant_count': len(rows), 'runtime_total_variants': sum((r['runtime_total'] for r in rows)), 'variants_created_during_performance': sum((bool(r['created_in_performance_windows']) for r in rows)), 'variants': rows, 'limitation': 'Cache timestamps establish specialization during the live windows, not total compiler wall time or sole-cause attribution.'}
_artifacts.write_text(run / 'compiler-variants.json', json.dumps(data, indent=2))
for key in ['variant_count', 'runtime_total_variants', 'variants_created_during_performance']:
    print(key, data[key])
if rows:
    representative = next((r for r in rows if r['runtime_total']), None) or next((r for r in rows if r['inferred_m'] and r['inferred_m'] > 512), rows[0])
    _artifacts.write_bytes(_artifacts.analysis_directory(run) / 'representative-activation.ttir', _artifacts.read_bytes(Path(representative['file'])))
