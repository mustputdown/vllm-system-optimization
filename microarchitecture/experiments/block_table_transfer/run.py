"""Actual pinned H2D BlockTable microbenchmark and a separate diagnostic trace."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import ast
import datetime
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.resources import gpu_empty, check_gpu_ownership
GPU = os.environ['GPU_INDEX']
gpu_empty()
os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(RUN, parents=True)
print(RUN, flush=True)

def load(name):
    p = ROOT / 'application/experiments/source_block_table/overlay' / name
    cls = next((x for x in ast.parse(_artifacts.read_text(p)).body if isinstance(x, ast.ClassDef) and x.name == 'BlockTable'))
    ns = {'np': np, 'torch': torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(p), 'exec'), ns)
    return ns['BlockTable']
classes = {'baseline': load('baseline_block_table.py'), 'dirty': load('block_table.py')}
rows = []
for batch in [1, 32, 128, 256]:
    for pattern in ['unchanged', 'all_rows_every_16_steps', 'one_row_every_step']:
        for mode, cls in classes.items():
            check_gpu_ownership(os.getpid())
            table = cls(16, batch, 256, 4096, True, torch.device('cuda'))
            for i in range(batch):
                table.add_row([i + 1] * 16, i)
            table.commit_block_table(batch)
            torch.cuda.synchronize()
            times = []
            gpu_times = []
            copies = []
            byte_counts = []
            for rep in range(7):
                ncopy = 0
                nbytes = 0
                start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                began = time.perf_counter()
                start.record()
                for step in range(128):
                    if pattern == 'all_rows_every_16_steps' and step % 16 == 0:
                        for i in range(batch):
                            table.add_row([i + 1 + step] * 16, i)
                    elif pattern == 'one_row_every_step':
                        table.add_row([step + 1] * 16, step % batch)
                    if mode == 'baseline':
                        lo, hi = (0, batch)
                    else:
                        lo, hi = (table._dirty_lo, min(table._dirty_hi, batch))
                    if lo < hi:
                        ncopy += 1
                        nbytes += (hi - lo) * 256 * 4
                    table.commit_block_table(batch)
                end.record()
                end.synchronize()
                times.append((time.perf_counter() - began) * 1000000.0 / 128)
                gpu_times.append(start.elapsed_time(end) * 1000 / 128)
                copies.append(ncopy)
                byte_counts.append(nbytes)
                assert torch.equal(table.block_table.cpu(), table.block_table_cpu)
            rows.append({'batch': batch, 'pattern': pattern, 'mode': mode, 'median_wall_us_per_step': statistics.median(times), 'median_gpu_span_us_per_step': statistics.median(gpu_times), 'wall_us_raw': times, 'gpu_span_us_raw': gpu_times, 'copies_per_128_steps': copies, 'bytes_per_128_steps': byte_counts, 'validated': True})
for mode, cls in classes.items():
    table = cls(16, 128, 256, 4096, True, torch.device('cuda'))
    for i in range(128):
        table.add_row([i + 1] * 16, i)
    table.commit_block_table(128)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for step in range(64):
            if step % 16 == 0:
                for i in range(128):
                    table.add_row([i + 1 + step] * 16, i)
            table.commit_block_table(128)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(RUN / f'{mode}.trace.json'))
    assert torch.equal(table.block_table.cpu(), table.block_table_cpu)
    trace = json.loads(_artifacts.read_text(RUN / f'{mode}.trace.json'))
    memcpy = [x for x in trace['traceEvents'] if x.get('cat') == 'gpu_memcpy' and 'HtoD' in x.get('name', '')]
    _artifacts.write_text(RUN / f'{mode}.trace-summary.json', json.dumps({'copies': len(memcpy), 'dur_us_sum': sum((x.get('dur', 0) for x in memcpy)), 'events': memcpy}, indent=2))
_artifacts.write_text(RUN / 'measurements.json', json.dumps({'gpu': GPU, 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'rows': rows, 'note': 'GPU span includes GPU idle while Python submits work; not isolated copy kernel latency. CPU wall includes dirty tracking and synthetic row updates. No hardware PMU counters.'}, indent=2))
record_source_hashes(RUN, sources=[Path(__file__)])
_artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'comparisons': len(rows)}, indent=2))
print('Finished', RUN, flush=True)
