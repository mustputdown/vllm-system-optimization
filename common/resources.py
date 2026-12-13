"""GPU ownership, service metrics and process observations."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import os
import subprocess
import time
import urllib.request
from pathlib import Path
PAGE = os.sysconf('SC_PAGE_SIZE')
HZ = os.sysconf('SC_CLK_TCK')

def metrics():
    with urllib.request.urlopen(f"http://127.0.0.1:{os.environ.get('PORT', '18880')}/metrics", timeout=3) as response:
        raw = response.read().decode()
    parsed = {}
    for line in raw.splitlines():
        if not line.startswith('vllm:'):
            continue
        key = line.split('{')[0].split()[0].removeprefix('vllm:')
        if key.endswith('_created'):
            continue
        if key.endswith('_bucket'):
            continue
        parsed[key] = parsed.get(key, 0.0) + float(line.rsplit(' ', 1)[1])
    required = ['num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc', 'num_preemptions_total']
    if any((key not in parsed for key in required)):
        raise RuntimeError('Required service metrics missing')
    return (raw, parsed)

def own_processes(root_pid):
    pending, seen, records = ([root_pid], set(), [])
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            base = Path(f'/proc/{pid}')
            parts = _artifacts.read_text(base / 'stat').rsplit(')', 1)[1].split()
            status = dict((line.split(':', 1) for line in _artifacts.read_text(base / 'status').splitlines() if ':' in line))
            records.append({'pid': pid, 'cpu_seconds': (int(parts[11]) + int(parts[12])) / HZ, 'rss_bytes': int(parts[21]) * PAGE, 'threads': int(parts[17]), 'voluntary_context_switches': int(status.get('voluntary_ctxt_switches', '0')), 'involuntary_context_switches': int(status.get('nonvoluntary_ctxt_switches', '0'))})
            pending.extend(map(int, _artifacts.read_text(base / 'task' / str(pid) / 'children').split()))
        except (OSError, ValueError, IndexError):
            continue
    return records

def gpu_empty():
    GPU = os.environ['GPU_INDEX']
    for _ in range(3):
        processes = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
        if any((x.strip().isdigit() for x in processes.splitlines())):
            raise RuntimeError(f'GPU {GPU} already has a compute process')
        raw = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        used, util = map(int, raw.strip().split(','))
        if used >= 1024 or util >= 20:
            raise RuntimeError(f'GPU {GPU} busy: {used} MiB, {util}%')
        time.sleep(1)

def check_gpu_ownership(server_pid):
    GPU = os.environ['GPU_INDEX']
    ours = {x['pid'] for x in own_processes(server_pid)}
    raw = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    foreign = {int(x.strip()) for x in raw.splitlines() if x.strip().isdigit()} - ours
    if foreign:
        raise RuntimeError(f'Another compute process appeared on GPU {GPU}: {sorted(foreign)}')
