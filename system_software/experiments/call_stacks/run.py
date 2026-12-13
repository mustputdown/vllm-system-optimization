"""Capture serving-only Python stacks of our own warmed vLLM process tree."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from common.resources import gpu_empty, check_gpu_ownership, metrics
BIN = Path(sys.executable).parent
GPU = os.environ['GPU_INDEX']
PORT = int(os.environ.get('PORT', '18880'))
BASE = f'http://127.0.0.1:{PORT}'
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
DATA = ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

def main():
    gpu_empty()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', PORT))
    _artifacts.mkdir(RUN, parents=True)
    print(RUN, flush=True)
    for name in ['run.py', 'launcher.py', 'render.py', 'README.md']:
        if Path(HERE / name).suffix == '.py':
            record_source_hashes(RUN, sources=[HERE / name])
        elif Path(HERE / name).suffix != '.md':
            _artifacts.write_bytes(RUN / name, _artifacts.read_bytes(HERE / name))
    import hashlib
    _artifacts.write_text(RUN / 'provenance.json', json.dumps({'python': sys.version, 'dataset_sha256': hashlib.sha256(_artifacts.read_bytes(DATA)).hexdigest(), 'sampling': 'Python nonblocking 49 Hz, 20 s', 'native_stacks': False}, indent=2))
    for name, command in [('pip-freeze.txt', [str(BIN / 'python'), '-m', 'pip', 'freeze']), ('py-spy-version.txt', ['py-spy', '--version']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', GPU])]:
        with _artifacts.open_file(RUN / name, 'w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    server_cmd = [str(BIN / 'vllm'), 'serve', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--no-enable-prefix-caching', '--generation-config', 'vllm', '--max-num-batched-tokens', '2048']
    _artifacts.write_text(RUN / 'server-command.json', json.dumps(server_cmd, indent=2))
    common = [str(BIN / 'vllm'), 'bench', 'serve', '--backend', 'vllm', '--model', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dataset-name', 'sharegpt', '--dataset-path', str(DATA), '--ignore-eos', '--temperature', '0', '--seed', '20261209']
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    launcher = client = None
    samples = []
    try:
        with _artifacts.open_file(RUN / 'tracer.log', 'w') as log:
            launcher = subprocess.Popen([str(BIN / 'python'), str(HERE / 'launcher.py'), str(RUN)], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        for _ in range(180):
            if launcher.poll() is not None:
                raise RuntimeError('Launcher/server exited; inspect logs')
            if _artifacts.exists(RUN / 'server.pid'):
                pid = int(_artifacts.read_text(RUN / 'server.pid'))
                check_gpu_ownership(pid)
                try:
                    with urllib.request.urlopen(BASE + '/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
            time.sleep(2)
        else:
            raise TimeoutError('Startup timeout')
        for label, count, rate in [('warmup', 20, 2), ('diagnostic', 512, 16)]:
            command = common + ['--num-prompts', str(count), '--request-rate', str(rate)]
            if label == 'diagnostic':
                command += ['--save-result', '--save-detailed', '--result-dir', str(RUN), '--result-filename', 'diagnostic.json']
            _artifacts.write_text(RUN / (label + '-command.json'), json.dumps(command, indent=2))
            print('Starting', label, flush=True)
            with _artifacts.open_file(RUN / (label + '.log'), 'w') as log:
                client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                deadline = time.monotonic() + 180
                while client.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Workload timeout')
                    check_gpu_ownership(pid)
                    if label == 'diagnostic':
                        raw, m = metrics()
                        samples.append({'time': time.time(), **m})
                        if m['num_requests_running'] >= 80 and (not _artifacts.exists(RUN / 'capture.gate')):
                            _artifacts.write_text(RUN / 'capture.gate', str(time.time()))
                            print('Capture triggered with', m['num_requests_running'], 'running requests', flush=True)
                    time.sleep(1)
                if client.returncode:
                    raise RuntimeError('Workload failed')
                client = None
        if not _artifacts.exists(RUN / 'capture.gate'):
            raise RuntimeError('Capture threshold not reached')
        launcher.wait(timeout=30)
        if launcher.returncode:
            raise RuntimeError('Tracer failed; inspect tracer.log')
        d = json.loads(_artifacts.read_text(RUN / 'diagnostic.json'))
        validated = d['completed'] == 512 and (not any(d['errors'])) and (_artifacts.stat(RUN / 'stacks.folded').st_size > 0)
        _artifacts.write_text(RUN / 'status.json', json.dumps({'validated': validated, 'diagnostic_only': True, 'gpu': GPU, 'port': PORT, 'completed': d['completed'], 'python_stacks_only': True, 'native_kernel_stacks': False, 'sampling_hz': 49, 'duration_s': 20}, indent=2))
        if not validated:
            raise RuntimeError('Validation failed')
        subprocess.run([str(BIN / 'python'), str(HERE / 'render.py'), str(RUN)], check=True)
        subprocess.run([str(BIN / 'python'), str(ROOT / 'system_software/experiments/call_stacks/summarize.py'), str(RUN)], cwd=ROOT, check=True)
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'error': repr(exc)}, indent=2))
        raise
    finally:
        _artifacts.write_text(RUN / 'service-metrics.json', json.dumps(samples, indent=2))
        group_stop(client)
        group_stop(launcher)
        if launcher:
            for _ in range(20):
                try:
                    os.killpg(launcher.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.5)
            else:
                try:
                    os.killpg(launcher.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    print('Finished', RUN, flush=True)
if __name__ == '__main__':
    main()
