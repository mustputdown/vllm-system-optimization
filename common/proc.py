"""Read only our explicitly supplied PID tree; no perf or global policy changes."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
from pathlib import Path
import re

def thread_scheduler(processes):
    result = []
    for process in processes:
        pid = process['pid']
        base = Path(f'/proc/{pid}/task')
        try:
            tasks = list(_artifacts.iter_files(base))
        except OSError:
            continue
        for task in tasks:
            try:
                fields = list(map(int, _artifacts.read_text(task / 'schedstat').split()))
                result.append({'pid': pid, 'tid': int(task.name), 'runtime_ns': fields[0], 'runqueue_wait_ns': fields[1], 'timeslices': fields[2]})
            except (OSError, ValueError, IndexError):
                continue
    return result

def topology(processes):
    result = []
    for process in processes:
        pid = process['pid']
        try:
            base = Path(f'/proc/{pid}')
            status = _artifacts.read_text(base / 'status')
            numa = _artifacts.read_text(base / 'numa_maps')
            allowed = {line.split(':', 1)[0]: line.split(':', 1)[1].strip() for line in status.splitlines() if line.startswith(('Cpus_allowed_list:', 'Mems_allowed_list:'))}
            totals = {}
            for node, pages in re.findall('\\bN(\\d+)=(\\d+)', numa):
                totals[node] = totals.get(node, 0) + int(pages)
            result.append({'pid': pid, **allowed, 'numa_page_counts': totals, 'numa_maps': numa})
        except OSError:
            continue
    return result
