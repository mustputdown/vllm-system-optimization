"""Independent full GSM8K evaluation: no quality requests in performance windows."""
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
import urllib.request
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from common.resources import gpu_empty, check_gpu_ownership
BIN = Path(sys.executable).parent
GPU = os.environ['GPU_INDEX']
PORT = int(os.environ.get('PORT', '18884'))
BASE = f'http://127.0.0.1:{PORT}'
RUN = _artifacts.raw_directory(HERE / 'runs/quality' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
phases = [{'name': 'baseline', 'budget': 2048}, {'name': 'dirty_rows', 'budget': 2048, 'dirty': True}, {'name': 'adaptive_balanced', 'budget': 4096, 'adaptive': True, 'scheduler_cls': 'application.experiments.adaptive_scheduler.balanced.BalancedScheduler'}]

def main():
    gpu_empty()
    _artifacts.mkdir(RUN, parents=True)
    print(RUN, flush=True)
    _artifacts.write_text(RUN / 'plan.json', json.dumps({'phases': phases, 'dataset': 'GSM8K full test 1319', 'max_tokens': 512, 'temperature': 0, 'concurrency': 64, 'seed': 20261209, 'gpu': GPU}, indent=2))
    record_source_hashes(RUN, sources=[Path(__file__)])
    record_source_hashes(RUN, sources=[ROOT / 'common/quality.py'])
    envbase = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(HERE.parent / 'source_block_table/overlay') + os.pathsep + str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')}
    server = client = None
    try:
        for phase in phases:
            gpu_empty()
            out = RUN / phase['name']
            _artifacts.mkdir(out)
            env = {**envbase, 'VLLM_LOCAL_BLOCK_TABLE': '1' if phase.get('dirty') else '0', 'VLLM_ADAPTIVE_BUDGET': '1' if phase.get('adaptive') else '0', 'VLLM_STEP_TARGET_MS': '35', 'VLLM_POLICY_LOG': str(out / 'scheduler-steps.jsonl')}
            cmd = [str(BIN / 'vllm'), 'serve', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct'), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--no-enable-prefix-caching', '--generation-config', 'vllm', '--max-num-batched-tokens', str(phase['budget']), '--scheduler-cls', phase.get('scheduler_cls', 'application.experiments.adaptive_scheduler.scheduler.MeasuredScheduler')]
            _artifacts.write_text(out / 'command.json', json.dumps(cmd, indent=2))
            print('Starting quality', phase['name'], flush=True)
            with _artifacts.open_file(out / 'server.log', 'w') as f:
                server = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError('Server exited')
                check_gpu_ownership(server.pid)
                try:
                    with urllib.request.urlopen(BASE + '/health', timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError('Startup timeout')
            command = [str(BIN / 'python'), str(ROOT / 'common/quality.py'), BASE, str(ROOT / 'data/raw/gsm8k_test.jsonl'), str(out / 'gsm8k.json')]
            with _artifacts.open_file(out / 'quality.log', 'w') as f:
                client = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                deadline = time.monotonic() + 600
                while client.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Quality timeout')
                    check_gpu_ownership(server.pid)
                    time.sleep(3)
                if client.returncode:
                    raise RuntimeError('Quality failed')
                client = None
            d = json.loads(_artifacts.read_text(out / 'gsm8k.json'))
            assert d['n'] == 1319
            print('Finished quality', phase['name'], d['correct'], '/', d['n'], flush=True)
            group_stop(server)
            server = None
            time.sleep(2)
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'evaluated_questions': 3957}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'error': repr(exc)}, indent=2))
        raise
    finally:
        group_stop(client)
        group_stop(server)
    print('Finished quality run', RUN, flush=True)
if __name__ == '__main__':
    main()
