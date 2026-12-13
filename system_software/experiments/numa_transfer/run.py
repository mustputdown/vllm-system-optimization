from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
from common.process import group_stop
GPU = os.environ['GPU_INDEX']
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

def expand(s):
    result = []
    for part in s.strip().split(','):
        if '-' in part:
            a, b = map(int, part.split('-'))
            result.extend(range(a, b + 1))
        else:
            result.append(int(part))
    return result

def cpu_ticks():
    d = {}
    for line in _artifacts.read_text(Path('/proc/stat')).splitlines():
        key, *v = line.split()
        if key.startswith('cpu') and key[3:].isdigit():
            d[int(key[3:])] = list(map(int, v))
    return d

def main():
    gpu_empty()
    _artifacts.mkdir(RUN, parents=True)
    print(RUN, flush=True)
    topo = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)
    _artifacts.write_text(RUN / 'topology.txt', topo)
    line = next((l for l in topo.splitlines() if l.startswith('GPU' + GPU + '\t')))
    fields = line.split()
    local_node = int(fields[-2])
    remote_node = 1 - local_node
    before = cpu_ticks()
    time.sleep(0.4)
    after = cpu_ticks()
    allowed = os.sched_getaffinity(0)

    def pick(node):
        cores = [c for c in expand(_artifacts.read_text(Path(f'/sys/devices/system/node/node{node}/cpulist'))) if c in allowed]

        def busy(c):
            delta = [b - a for a, b in zip(before[c], after[c])]
            total = sum(delta[:8])
            idle = delta[3] + delta[4]
            return 1 - idle / max(total, 1)
        return sorted(cores, key=busy)[:4]
    config = {'gpu': GPU, 'local_node': local_node, 'remote_node': remote_node, 'affinities': {'local': pick(local_node), 'remote': pick(remote_node), 'unbound': sorted(allowed)}}
    _artifacts.write_text(RUN / 'config.json', json.dumps(config, indent=2))
    for name in ['run.py', 'worker.py', 'README.md']:
        if Path(HERE / name).suffix == '.py':
            record_source_hashes(RUN, sources=[HERE / name])
        elif Path(HERE / name).suffix != '.md':
            _artifacts.write_bytes(RUN / name, _artifacts.read_bytes(HERE / name))
    active = None
    try:
        for i, label in enumerate(['unbound', 'remote', 'local', 'local', 'remote', 'unbound']):
            gpu_empty()
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU}
            with _artifacts.open_file(RUN / f'{i}-{label}.log', 'w') as log:
                active = subprocess.Popen([sys.executable, str(HERE / 'worker.py'), str(RUN / 'config.json'), label, str(RUN / f'{i}-{label}.json')], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                deadline = time.monotonic() + 120
                while active.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Transfer calibration timeout')
                    check_gpu_ownership(active.pid)
                    time.sleep(1)
                if active.returncode:
                    raise RuntimeError('Calibration failed; see log')
                active = None
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'rounds': 6}, indent=2))
    finally:
        group_stop(active)
    print('Finished', RUN, flush=True)
if __name__ == '__main__':
    main()
