"""Attempt minimal counters on an idle device without changing permissions/clocks."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import datetime
import json
import os
from pathlib import Path
import signal
import sys
import subprocess
HERE = Path(__file__).resolve().parent
out = _artifacts.raw_directory(HERE / 'runs/counter-probes' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
_artifacts.mkdir(out, parents=True)
gpu = os.environ.get('GPU_INDEX', '2')
busy = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
if any((x.strip().isdigit() for x in busy.splitlines())):
    raise SystemExit('GPU is occupied; no probe launched')
script = out / 'gemm.py'
_artifacts.write_text(script, 'import torch\nx=torch.ones((1024,1024),device="cuda",dtype=torch.bfloat16)\ny=x@x\ntorch.cuda.synchronize()\n')
command = ['/usr/bin/ncu', '--section-folder', '/usr/lib/nsight-compute/sections', '--apply-rules', 'no', '--clock-control', 'none', '--cache-control', 'none', '--target-processes', 'application-only', '--launch-count', '1', '--kernel-name', 'regex:.*gemm.*', '--metrics', 'sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed', sys.executable, str(script)]
_artifacts.write_text(out / 'command.json', json.dumps(command, indent=2))
with _artifacts.open_file(out / 'output.log', 'w') as log:
    p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu}, start_new_session=True)
    try:
        code = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        code = -1
_artifacts.write_text(out / 'status.json', json.dumps({'gpu': gpu, 'returncode': code, 'note': 'No permission, clock or driver changes; failed collection is not performance evidence'}, indent=2))
print(out)
print(_artifacts.read_text(out / 'output.log')[-4000:])
