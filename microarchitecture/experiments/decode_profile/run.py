"""Isolate decode, capture short traces, then calibrate the same GPU."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import asyncio
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from application.experiments.kv_capacity.run import gpu_empty, check_gpu_ownership, metrics
from workload import run_batch, run_mixed
BIN = Path(sys.executable).parent
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
DATA = ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'
GPU = os.environ.get('GPU_INDEX', '')
PORT = int(os.environ.get('PORT', '18880'))
BASE = f'http://127.0.0.1:{PORT}'
MODE = os.environ.get('PROFILE_MODE', 'controlled')
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

def main():
    if not GPU.isdigit():
        raise SystemExit('Set GPU_INDEX to an assigned GPU')
    gpu_empty()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    _artifacts.mkdir(RUN, parents=True)
    print('Run directory:', RUN, flush=True)
    for name in ['run.py', 'workload.py', 'calibrate.py', 'analyze.py', 'README.md']:
        if Path(HERE / name).suffix == '.py':
            record_source_hashes(RUN, sources=[HERE / name])
        elif Path(HERE / name).suffix != '.md':
            _artifacts.write_bytes(RUN / name, _artifacts.read_bytes(HERE / name))
    _artifacts.write_bytes(RUN / 'model-config.json', _artifacts.read_bytes(MODEL / 'config.json'))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    prompt_ids = None
    source_id = None
    for item in json.loads(_artifacts.read_text(DATA)):
        ids = tokenizer.encode(item['conversations'][0]['value'], add_special_tokens=False)
        if len(ids) >= 256:
            prompt_ids, source_id = (ids[:256], item['id'])
            break
    if prompt_ids is None:
        raise RuntimeError('No eligible fixed prompt')
    _artifacts.write_text(RUN / 'prompt.json', json.dumps({'source_id': source_id, 'token_ids': prompt_ids, 'dataset_sha256': hashlib.sha256(_artifacts.read_bytes(DATA)).hexdigest()}, indent=2))
    _artifacts.write_text(RUN / 'environment.json', json.dumps({'gpu': GPU, 'port': PORT, 'model': str(MODEL), 'memory_budget': 0.9, 'mode': MODE}, indent=2))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_TORCH_PROFILER_DIR': str(RUN / 'traces'), 'VLLM_TORCH_PROFILER_WITH_STACK': '0', 'VLLM_TORCH_PROFILER_RECORD_SHAPES': '0', 'VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY': '0'}
    for name, command in [('pip-freeze.txt', [str(BIN / 'python'), '-m', 'pip', 'freeze']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', GPU]), ('cpu.txt', ['lscpu'])]:
        with _artifacts.open_file(RUN / name, 'w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    command = [str(BIN / 'vllm'), 'serve', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--no-enable-prefix-caching', '--generation-config', 'vllm']
    _artifacts.write_text(RUN / 'server-command.json', json.dumps(command, indent=2))
    server = monitor = calibration = None
    progress = []
    try:
        with _artifacts.open_file(RUN / 'server.log', 'w') as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        monitor = subprocess.Popen([str(BIN / 'python'), str(ROOT / 'common/monitor.py'), GPU, str(server.pid), str(RUN / 'gpu-telemetry.jsonl')], start_new_session=True)
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError('Server exited during initialization')
            try:
                with urllib.request.urlopen(BASE + '/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('Server startup timeout')
        check_gpu_ownership(server.pid)
        warm = asyncio.run(run_batch(BASE, prompt_ids, 8, 64))
        _artifacts.write_text(RUN / 'warmup.json', json.dumps(warm, indent=2))
        plan = [(batch, repeat, False) for batch in (1, 32, 128) for repeat in (1, 2)]
        plan += [(batch, 1, True) for batch in (1, 32, 128)]
        if MODE == 'mixed':
            import random
            ordered = json.loads(_artifacts.read_text(DATA))
            random.Random(20261209).shuffle(ordered)
            lengths = {x['id']: x for x in json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/lengths.json'))}
            requests = [{'id': x['id'], 'prompt': x['conversations'][0]['value'], 'input_tokens': lengths[x['id']]['input_tokens'], 'output_tokens': lengths[x['id']]['reference_output_tokens']} for x in ordered]
            print('Starting mixed ShareGPT diagnostic capture at 16 req/s', flush=True)
            time.sleep(2)
            raw, before = metrics()
            _artifacts.write_text(RUN / 'mixed.before.prom', raw)
            result = asyncio.run(run_mixed(BASE, requests))
            check_gpu_ownership(server.pid)
            time.sleep(2)
            raw, after = metrics()
            _artifacts.write_text(RUN / 'mixed.after.prom', raw)
            result['preemptions'] = after['num_preemptions_total'] - before['num_preemptions_total']
            target = RUN / 'traces/batch-mixed16'
            _artifacts.mkdir(target)
            for path in list(_artifacts.glob_files(RUN / 'traces', '*.json.gz')):
                path.rename(target / path.name)
            result['trace_files'] = [str(x.relative_to(RUN)) for x in _artifacts.glob_files(target, '*.json.gz')]
            result['validated'] = result['capture_condition_valid'] and result['preemptions'] == 0 and bool(result['trace_files'])
            _artifacts.write_text(RUN / 'profile-mixed16.json', json.dumps(result, indent=2))
            progress.append({k: v for k, v in result.items() if k != 'requests'})
            _artifacts.write_text(RUN / 'progress.json', json.dumps(progress, indent=2))
            print('Finished mixed capture', json.dumps(progress[-1]), flush=True)
            if not result['validated']:
                raise RuntimeError('Mixed capture validation failed')
            plan = []
        for batch, repeat, profile in plan:
            check_gpu_ownership(server.pid)
            label = f"{('profile' if profile else 'performance')}-batch-{batch}_rep-{repeat}"
            print('Starting', label, flush=True)
            time.sleep(2)
            raw, before = metrics()
            _artifacts.write_text(RUN / (label + '.before.prom'), raw)
            previous_traces = set(_artifacts.rglob_files(RUN / 'traces', '*.json.gz'))
            tokens = 1024 if profile and batch < 128 else 384
            result = asyncio.run(run_batch(BASE, prompt_ids, batch, tokens, profile))
            check_gpu_ownership(server.pid)
            time.sleep(2)
            raw, after = metrics()
            _artifacts.write_text(RUN / (label + '.after.prom'), raw)
            result['preemptions'] = after['num_preemptions_total'] - before['num_preemptions_total']
            result['label'] = label
            result['validated'] = len(result['requests']) == batch and result['preemptions'] == 0 and result['pure_decode_capture']
            if profile:
                target = RUN / 'traces' / f'batch-{batch}'
                _artifacts.mkdir(target)
                new_traces = set(_artifacts.rglob_files(RUN / 'traces', '*.json.gz')) - previous_traces
                for path in new_traces:
                    path.rename(target / path.name)
                result['trace_files'] = [str(x.relative_to(RUN)) for x in _artifacts.glob_files(target, '*.json.gz')]
                if not result['trace_files']:
                    result['validated'] = False
            _artifacts.write_text(RUN / (label + '.json'), json.dumps(result, indent=2))
            progress.append({key: value for key, value in result.items() if key != 'requests'})
            _artifacts.write_text(RUN / 'progress.json', json.dumps(progress, indent=2))
            print('Finished', label, 'validated=', result['validated'], 'preemptions=', result['preemptions'], flush=True)
            if not result['validated']:
                raise RuntimeError('Workload/profile validation failed')
        group_stop(server)
        server = None
        group_stop(monitor)
        monitor = None
        time.sleep(3)
        if MODE != 'mixed':
            gpu_empty()
            print('Starting GPU calibration after service shutdown', flush=True)
            with _artifacts.open_file(RUN / 'calibration.log', 'w') as log:
                calibration = subprocess.Popen([str(BIN / 'python'), str(HERE / 'calibrate.py'), str(RUN / 'calibration.json')], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                deadline = time.monotonic() + 120
                while calibration.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Calibration timeout')
                    check_gpu_ownership(calibration.pid)
                    time.sleep(3)
                if calibration.returncode:
                    raise RuntimeError('Calibration failed; see calibration.log')
                calibration = None
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'runs': len(progress)}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'type': type(exc).__name__, 'message': str(exc)}, indent=2))
        raise
    finally:
        group_stop(server)
        group_stop(monitor)
        group_stop(calibration)
        with _artifacts.open_file(RUN / 'gpu-after.txt', 'w') as log:
            subprocess.run(['nvidia-smi', '-q', '-i', GPU], stdout=log, stderr=subprocess.STDOUT)
        if progress:
            with _artifacts.open_file(RUN / 'analysis.log', 'w') as log:
                subprocess.run([str(BIN / 'python'), str(HERE / 'analyze.py'), str(RUN)], stdout=log, stderr=subprocess.STDOUT, env={**env, 'MPLCONFIGDIR': str(_artifacts.analysis_directory(RUN) / '.matplotlib-cache')}, check=True)
    print('Results:', RUN, flush=True)
if __name__ == '__main__':
    main()
