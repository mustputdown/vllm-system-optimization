"""Bounded adaptive load sweep, using the installed vLLM benchmark client."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import sys
import hashlib
import json
import os
import random
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
BIN = Path(sys.executable).parent
MODEL = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
DATA = ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'
SEED = 20261209
GPU = os.environ.get('GPU_INDEX', '')
PORT = int(os.environ.get('PORT', '18880'))
BASE = f'http://127.0.0.1:{PORT}'
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
METRICS = ['num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc', 'num_preemptions_total', 'generation_tokens_total', 'prompt_tokens_total']

def gpu_query():
    return subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)

def scrape():
    with urllib.request.urlopen(BASE + '/metrics', timeout=3) as response:
        content = response.read().decode()
    values = {key: 0.0 for key in METRICS}
    for line in content.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        key = line.split('{')[0].split()[0].removeprefix('vllm:')
        if key in values:
            values[key] += float(line.rsplit(' ', 1)[1])
    return values

def main():
    if not GPU.isdigit():
        raise SystemExit('Set GPU_INDEX to one assigned GPU index')
    for _ in range(3):
        used, util = map(int, gpu_query().strip().split(','))
        if used >= 1024 or util >= 20:
            raise SystemExit(f'GPU {GPU} busy ({used} MiB, {util}%); refusing to start')
        time.sleep(1)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    _artifacts.mkdir(RUN, parents=True)
    print('Run directory:', RUN, flush=True)
    for path in [HERE / 'README.md', Path(__file__), ROOT / 'data/prepared/sharegpt/manifest.json']:
        if Path(path).suffix == '.py':
            record_source_hashes(RUN, sources=[path])
        elif Path(path).suffix != '.md':
            _artifacts.write_bytes(RUN / path.name, _artifacts.read_bytes(path))
    for path in [HERE / 'analyze.py', ROOT / 'application/experiments/baseline/summarize.py', ROOT / 'common/monitor.py', ROOT / 'common/process.py']:
        if Path(path).suffix == '.py':
            record_source_hashes(RUN, sources=[path])
        elif Path(path).suffix != '.md':
            _artifacts.write_bytes(RUN / path.name, _artifacts.read_bytes(path))
    _artifacts.write_bytes(RUN / 'model-config.json', _artifacts.read_bytes(MODEL / 'config.json'))
    ordered = json.loads(_artifacts.read_text(DATA))
    random.Random(SEED).shuffle(ordered)
    lengths = {x['id']: x for x in json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/lengths.json'))}
    expected = [lengths[x['id']] for x in ordered]
    _artifacts.write_text(RUN / 'requests.json', json.dumps(expected, indent=2))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=GPU, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    _artifacts.write_text(RUN / 'environment.json', json.dumps({'gpu_index': GPU, 'model': str(MODEL), 'dataset': str(DATA), 'seed': SEED, 'dataset_sha256': hashlib.sha256(_artifacts.read_bytes(DATA)).hexdigest(), 'port': PORT, 'requests_per_run': len(expected)}, indent=2))
    for name, command in [('pip-freeze.txt', [str(BIN / 'python'), '-m', 'pip', 'freeze']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', GPU]), ('cpu.txt', ['lscpu']), ('kernel.txt', ['uname', '-a'])]:
        with _artifacts.open_file(RUN / name, 'w') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    server_cmd = [str(BIN / 'vllm'), 'serve', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.80', '--no-enable-prefix-caching', '--generation-config', 'vllm']
    _artifacts.write_text(RUN / 'server-command.json', json.dumps(server_cmd, indent=2))
    server = monitor = None
    active = None
    results = []
    try:
        with _artifacts.open_file(RUN / 'server.log', 'w') as log:
            server = subprocess.Popen(server_cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        monitor = subprocess.Popen([str(BIN / 'python'), str(ROOT / 'common/monitor.py'), GPU, str(server.pid), str(RUN / 'gpu-telemetry.jsonl')], start_new_session=True)
        ready = False
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError('Server exited during startup; see server.log')
            try:
                with urllib.request.urlopen(BASE + '/health', timeout=2) as response:
                    ready = response.status == 200
            except Exception:
                pass
            if ready:
                break
            time.sleep(2)
        if not ready:
            raise RuntimeError('Server startup timeout')
        common = [str(BIN / 'vllm'), 'bench', 'serve', '--backend', 'vllm', '--model', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dataset-name', 'sharegpt', '--dataset-path', str(DATA), '--ignore-eos', '--temperature', '0', '--seed', str(SEED)]
        with _artifacts.open_file(RUN / 'warmup.log', 'w') as log:
            subprocess.run(common + ['--num-prompts', '20', '--request-rate', '2'], stdout=log, stderr=subprocess.STDOUT, env=env, timeout=120, check=True)

        def measure(rate, repeat):
            nonlocal active
            name = f'rate-{rate:g}_rep-{repeat}'
            print('Starting', name, datetime.datetime.now(datetime.timezone.utc).isoformat(), flush=True)
            command = common + ['--num-prompts', str(len(expected)), '--request-rate', str(rate), '--metric-percentiles', '50,95,99', '--percentile-metrics', 'ttft,tpot,e2el', '--save-result', '--save-detailed', '--result-dir', str(RUN), '--result-filename', name + '.json']
            _artifacts.write_text(RUN / (name + '.command.json'), json.dumps(command, indent=2))
            stop = threading.Event()
            samples = []

            def sample():
                with _artifacts.open_file(RUN / (name + '.metrics.jsonl'), 'w', buffering=1) as stream:
                    while not stop.is_set():
                        try:
                            record = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **scrape()}
                            samples.append(record)
                        except Exception as exc:
                            record = {'error': str(exc)}
                        stream.write(json.dumps(record) + '\n')
                        stop.wait(1)
            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            try:
                with _artifacts.open_file(RUN / (name + '.log'), 'w') as log:
                    active = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    active.wait(timeout=240)
                    if active.returncode:
                        raise RuntimeError(name + ' client failed')
            finally:
                stop.set()
                sampler.join(timeout=5)
                group_stop(active)
                active = None
            d = json.loads(_artifacts.read_text(RUN / (name + '.json')))
            checks = {'completed': d['completed'] == len(expected), 'errors': len(d['errors']) == len(expected) and (not any(d['errors'])), 'input_lens': d['input_lens'] == [x['input_tokens'] for x in expected], 'output_lens': d['output_lens'] == [x['reference_output_tokens'] for x in expected]}
            _artifacts.write_text(RUN / (name + '.validation.json'), json.dumps(checks, indent=2))
            if not all(checks.values()):
                raise RuntimeError(name + ' workload validation failed')
            busy = [x for x in samples if x['num_requests_running'] + x['num_requests_waiting'] > 0]
            row = {k: d[k] for k in ['request_throughput', 'output_throughput', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms']}
            row.update(rate=rate, repeat=repeat, queue_fraction=sum((x['num_requests_waiting'] > 0 for x in busy)) / max(1, len(busy)), max_waiting=max((x['num_requests_waiting'] for x in samples), default=0), max_kv_usage=max((x['kv_cache_usage_perc'] for x in samples), default=0), preemptions=max((x['num_preemptions_total'] for x in samples), default=0) - min((x['num_preemptions_total'] for x in samples), default=0))
            results.append(row)
            _artifacts.write_text(RUN / 'search-progress.json', json.dumps(results, indent=2))
            print('Finished', name, json.dumps(row), flush=True)
            return row
        previous = None
        bracket = None
        for rate in [4, 8, 16, 32, 64, 128]:
            row = measure(rate, 1)
            if row['p95_ttft_ms'] > 60000:
                raise RuntimeError('Safety stop: TTFT p95 above 60 seconds')
            if previous:
                gain = row['output_throughput'] / previous['output_throughput']
                if row['preemptions'] > 0 or (gain < 1.25 and (row['queue_fraction'] >= 0.1 or row['p95_ttft_ms'] >= 2 * previous['p95_ttft_ms'])):
                    bracket = (previous['rate'], rate)
                    break
            previous = row
        if bracket:
            print('Candidate interval:', bracket, flush=True)
            low, high = bracket
            for repeat in (2, 3):
                for rate in (low, high):
                    row = measure(rate, repeat)
                    if row['p95_ttft_ms'] > 60000:
                        raise RuntimeError('Safety stop during confirmation')
            for repeat in (1, 2, 3):
                row = measure((low + high) // 2, repeat)
                if row['p95_ttft_ms'] > 60000:
                    raise RuntimeError('Safety stop during midpoint refinement')
        _artifacts.write_text(RUN / 'search-result.json', json.dumps({'candidate_interval': bracket, 'status': 'completed', 'runs': len(results), 'note': 'Finite-batch search; interpret queue and latency with throughput.'}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'type': type(exc).__name__, 'message': str(exc)}, indent=2))
        raise
    finally:
        group_stop(active)
        group_stop(server)
        group_stop(monitor)
        with _artifacts.open_file(RUN / 'gpu-after.txt', 'w') as f:
            subprocess.run(['nvidia-smi', '-q', '-i', GPU], stdout=f, stderr=subprocess.STDOUT)
        if results:
            with _artifacts.open_file(RUN / 'summary.log', 'w') as f:
                subprocess.run([str(BIN / 'python'), str(ROOT / 'application/experiments/baseline/summarize.py'), str(RUN)], stdout=f, stderr=subprocess.STDOUT, env={**env, 'MPLCONFIGDIR': str(_artifacts.analysis_directory(RUN) / '.matplotlib-cache')})
            with _artifacts.open_file(RUN / 'load-analysis.log', 'w') as f:
                subprocess.run([str(BIN / 'python'), str(HERE / 'analyze.py'), str(RUN)], stdout=f, stderr=subprocess.STDOUT, env={**env, 'MPLCONFIGDIR': str(_artifacts.analysis_directory(RUN) / '.matplotlib-cache')})
    print('Results:', RUN, flush=True)
if __name__ == '__main__':
    main()
