"""Become the tracer after launching its own child (compatible with Yama scope 1)."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
import os
from pathlib import Path
import subprocess
import sys
import time
run = Path(sys.argv[1])
command = json.loads(_artifacts.read_text(run / 'server-command.json'))
with _artifacts.open_file(run / 'server.log', 'w') as log:
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
_artifacts.write_text(run / 'server.pid', str(server.pid))
while not _artifacts.exists(run / 'capture.gate'):
    if server.poll() is not None:
        raise SystemExit(server.returncode or 1)
    time.sleep(0.1)
spy = 'py-spy'
command = [spy, 'record', '--pid', str(server.pid), '--subprocesses', '--nonblocking', '--rate', '49', '--duration', '20', '--format', 'raw', '--full-filenames', '--threads', '-o', str(run / 'stacks.folded')]
_artifacts.write_text(run / 'tracer-command.json', json.dumps(command, indent=2))
os.execvp(spy, command)
