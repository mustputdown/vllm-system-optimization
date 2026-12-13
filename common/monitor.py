"""Read-only GPU telemetry while the benchmark server is alive."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse
import datetime
import json
import os
import subprocess
import time
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('gpu')
parser.add_argument('server_pid', type=int)
parser.add_argument('output', type=Path)
args = parser.parse_args()
with _artifacts.open_file(args.output, 'a', buffering=1) as stream:
    while True:
        try:
            os.kill(args.server_pid, 0)
        except ProcessLookupError:
            break
        record = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        for name, query in [('gpu', ['--query-gpu=uuid,memory.used,utilization.gpu,power.draw,temperature.gpu']), ('processes', ['--query-compute-apps=gpu_uuid,pid,used_gpu_memory'])]:
            result = subprocess.run(['nvidia-smi', '-i', args.gpu, *query, '--format=csv,noheader,nounits'], capture_output=True, text=True)
            record[name] = result.stdout.strip()
            record[name + '_error'] = result.stderr.strip() if result.returncode else None
        stream.write(json.dumps(record) + '\n')
        time.sleep(5)
