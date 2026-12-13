"""Process-local affinity and pinned-buffer first-touch; no system policy writes."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
import os
from pathlib import Path
import statistics
import sys
import time
config = json.loads(_artifacts.read_text(Path(sys.argv[1])))
label = sys.argv[2]
cpus = config['affinities'][label]
os.sched_setaffinity(0, cpus)
import torch
torch.set_num_threads(1)
torch.cuda.init()

def placement(address):
    maps = _artifacts.read_text(Path('/proc/self/maps')).splitlines()
    numa = _artifacts.read_text(Path('/proc/self/numa_maps')).splitlines()
    for line in maps:
        bounds = line.split()[0]
        lo, hi = [int(x, 16) for x in bounds.split('-')]
        if lo <= address < hi:
            key = line.split('-')[0]
            return {'vma': line, 'numa_map': next((x for x in numa if x.split()[0] == key), None)}
    return None
rows = []
for size in [4096, 16384, 65536, 262144, 1048576, 8388608, 67108864]:
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    host.fill_(37)
    dest = torch.empty(size, dtype=torch.uint8, device='cuda')
    for _ in range(10):
        dest.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    times = []
    hosttimes = []
    iterations = 100 if size <= 1048576 else 20
    for _ in range(9):
        start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        wall = time.perf_counter()
        start.record()
        for _ in range(iterations):
            dest.copy_(host, non_blocking=True)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iterations)
        hosttimes.append((time.perf_counter() - wall) * 1000000.0 / iterations)
    assert torch.equal(dest.cpu(), host)
    rows.append({'bytes': size, 'gpu_event_us_median': statistics.median(times), 'wall_us_median': statistics.median(hosttimes), 'gpu_event_us_raw': times, 'wall_us_raw': hosttimes, 'placement': placement(host.data_ptr())})
record = {'label': label, 'allowed_cpus': sorted(os.sched_getaffinity(0)), 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'rows': rows}
_artifacts.write_text(Path(sys.argv[3]), json.dumps(record, indent=2))
print(label, [(x['bytes'], round(x['gpu_event_us_median'], 2)) for x in rows], flush=True)
