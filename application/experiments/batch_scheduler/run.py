"""Compare token scheduling budgets under the fixed no-preemption configuration."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from common.provenance import record_source_hashes
import datetime
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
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
GPU = os.environ.get('GPU_INDEX', '')
PORT = int(os.environ.get('PORT', '18880'))
BASE = f'http://127.0.0.1:{PORT}'
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
PAGE = os.sysconf('SC_PAGE_SIZE')
HZ = os.sysconf('SC_CLK_TCK')

def metrics():
    with urllib.request.urlopen(BASE + '/metrics', timeout=3) as response:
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
    ours = {x['pid'] for x in own_processes(server_pid)}
    raw = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    foreign = {int(x.strip()) for x in raw.splitlines() if x.strip().isdigit()} - ours
    if foreign:
        raise RuntimeError(f'Another compute process appeared on GPU {GPU}: {sorted(foreign)}')

def main():
    if not GPU.isdigit():
        raise SystemExit('Set GPU_INDEX to an assigned GPU')
    gpu_empty()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', PORT))
    _artifacts.mkdir(RUN, parents=True)
    print('Run directory:', RUN, flush=True)
    plan = json.loads(_artifacts.read_text(HERE / 'plan.json'))
    for path in [HERE / 'run.py', HERE / 'README.md', HERE / 'plan.json', HERE / 'analyze.py', ROOT / 'common/monitor.py', ROOT / 'common/process.py']:
        if Path(path).suffix == '.py':
            record_source_hashes(RUN, sources=[path])
        elif Path(path).suffix != '.md':
            _artifacts.write_bytes(RUN / path.name, _artifacts.read_bytes(path))
    ordered = json.loads(_artifacts.read_text(DATA))
    random.Random(plan['seed']).shuffle(ordered)
    lengths = {x['id']: x for x in json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/lengths.json'))}
    expected = [lengths[x['id']] for x in ordered]
    if len(expected) != plan['requests_per_run']:
        raise RuntimeError('Dataset count does not match plan')
    _artifacts.write_text(RUN / 'requests.json', json.dumps(expected, indent=2))
    _artifacts.write_bytes(RUN / 'model-config.json', _artifacts.read_bytes(MODEL / 'config.json'))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    _artifacts.write_text(RUN / 'environment.json', json.dumps({'gpu': GPU, 'port': PORT, 'model': str(MODEL), 'dataset': str(DATA), 'dataset_sha256': hashlib.sha256(_artifacts.read_bytes(DATA)).hexdigest(), 'pid': os.getpid()}, indent=2))
    for name, command in [('pip-freeze.txt', [str(BIN / 'python'), '-m', 'pip', 'freeze']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', GPU]), ('cpu.txt', ['lscpu']), ('kernel.txt', ['uname', '-a'])]:
        with _artifacts.open_file(RUN / name, 'w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    common = [str(BIN / 'vllm'), 'bench', 'serve', '--backend', 'vllm', '--model', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dataset-name', 'sharegpt', '--dataset-path', str(DATA), '--ignore-eos', '--temperature', '0', '--seed', str(plan['seed'])]
    rows = []
    server = active = monitor = None
    try:
        for phase in plan['phases']:
            gpu_empty()
            out = RUN / phase['name']
            _artifacts.mkdir(out)
            command = [str(BIN / 'vllm'), 'serve', str(MODEL), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', str(phase['gpu_memory_utilization']), '--no-enable-prefix-caching', '--generation-config', 'vllm', '--max-num-batched-tokens', str(phase['max_num_batched_tokens'])]
            _artifacts.write_text(out / 'server-command.json', json.dumps(command, indent=2))
            print('Starting phase', phase['name'], flush=True)
            with _artifacts.open_file(out / 'server.log', 'w') as log:
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            monitor = subprocess.Popen([str(BIN / 'python'), str(ROOT / 'common/monitor.py'), GPU, str(server.pid), str(out / 'gpu-telemetry.jsonl')], start_new_session=True)
            for attempt in range(180):
                if server.poll() is not None:
                    raise RuntimeError('Server exited during startup')
                check_gpu_ownership(server.pid)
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
            with _artifacts.open_file(out / 'warmup.log', 'w') as log:
                active = subprocess.Popen(common + ['--num-prompts', '20', '--request-rate', '2'], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                active.wait(timeout=120)
                if active.returncode:
                    raise RuntimeError('Warmup failed')
                active = None
            for rate in phase['rates']:
                for repeat in range(1, phase['repeats'] + 1):
                    check_gpu_ownership(server.pid)
                    name = f'rate-{rate}_rep-{repeat}'
                    print('Starting', phase['name'], name, flush=True)
                    time.sleep(2)
                    raw, before = metrics()
                    if before['num_requests_running'] or before['num_requests_waiting']:
                        raise RuntimeError('Server has unfinished requests before measurement')
                    _artifacts.write_text(out / (name + '.before.prom'), raw)
                    stop = threading.Event()
                    samples, sample_errors = ([], [])

                    def sample():
                        with _artifacts.open_file(out / (name + '.metrics.jsonl'), 'w', buffering=1) as log:
                            while not stop.is_set():
                                try:
                                    _, value = metrics()
                                    record = {'monotonic': time.monotonic(), 'metrics': value, 'processes': own_processes(server.pid)}
                                    samples.append(record)
                                except Exception as exc:
                                    record = {'error': str(exc)}
                                    sample_errors.append(str(exc))
                                log.write(json.dumps(record) + '\n')
                                stop.wait(1)
                    sampler = threading.Thread(target=sample, daemon=True)
                    sampler.start()
                    bench_cmd = common + ['--num-prompts', str(len(expected)), '--request-rate', str(rate), '--metric-percentiles', '50,95,99', '--percentile-metrics', 'ttft,tpot,e2el', '--save-result', '--save-detailed', '--result-dir', str(out), '--result-filename', name + '.json']
                    _artifacts.write_text(out / (name + '.command.json'), json.dumps(bench_cmd, indent=2))
                    try:
                        with _artifacts.open_file(out / (name + '.log'), 'w') as log:
                            active = subprocess.Popen(bench_cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                            deadline = time.monotonic() + 240
                            while active.poll() is None:
                                if time.monotonic() > deadline:
                                    raise TimeoutError('Client timeout')
                                check_gpu_ownership(server.pid)
                                time.sleep(5)
                            if active.returncode:
                                raise RuntimeError('Benchmark client failed')
                            active = None
                        for _ in range(10):
                            raw, after = metrics()
                            count_delta = after.get('request_queue_time_seconds_count', 0) - before.get('request_queue_time_seconds_count', 0)
                            if count_delta >= len(expected) + 1 and (not after['num_requests_running']) and (not after['num_requests_waiting']):
                                break
                            time.sleep(1)
                        _artifacts.write_text(out / (name + '.after.prom'), raw)
                    finally:
                        stop.set()
                        sampler.join(timeout=5)
                        group_stop(active)
                        active = None
                    d = json.loads(_artifacts.read_text(out / (name + '.json')))
                    checks = {'completed': d['completed'] == len(expected), 'errors': len(d['errors']) == len(expected) and (not any(d['errors'])), 'input_lens': d['input_lens'] == [x['input_tokens'] for x in expected], 'output_lens': d['output_lens'] == [x['reference_output_tokens'] for x in expected]}
                    _artifacts.write_text(out / (name + '.validation.json'), json.dumps(checks, indent=2))
                    if not all(checks.values()) or not samples:
                        raise RuntimeError('Workload validation failed or no service samples')
                    row = {key: d[key] for key in ['completed', 'request_throughput', 'output_throughput', 'mean_ttft_ms', 'p95_ttft_ms', 'p95_tpot_ms', 'p95_e2el_ms']}
                    row.update(phase=phase['name'], memory_budget=phase['gpu_memory_utilization'], token_budget=phase['max_num_batched_tokens'], rate=rate, repeat=repeat, max_waiting=max((x['metrics']['num_requests_waiting'] for x in samples)), max_running=max((x['metrics']['num_requests_running'] for x in samples)), max_kv_usage=max((x['metrics']['kv_cache_usage_perc'] for x in samples)), preemptions=after['num_preemptions_total'] - before['num_preemptions_total'], sample_errors=len(sample_errors))
                    for key in ['request_queue_time_seconds', 'request_prefill_time_seconds', 'request_decode_time_seconds', 'request_inference_time_seconds']:
                        count = after.get(key + '_count', 0) - before.get(key + '_count', 0)
                        total = after.get(key + '_sum', 0) - before.get(key + '_sum', 0)
                        row[key + '_count'] = count
                        row[key + '_mean_ms'] = 1000 * total / count if count > 0 else None
                    row['stage_metric_count_valid'] = all((row[key + '_count'] == len(expected) + 1 for key in ['request_queue_time_seconds', 'request_prefill_time_seconds', 'request_decode_time_seconds', 'request_inference_time_seconds']))
                    rows.append(row)
                    _artifacts.write_text(RUN / 'progress.json', json.dumps(rows, indent=2))
                    print('Finished', json.dumps(row), flush=True)
                    if row['p95_ttft_ms'] > 60000:
                        raise RuntimeError('TTFT safety limit exceeded')
            group_stop(server)
            server = None
            group_stop(monitor)
            monitor = None
            time.sleep(3)
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'runs': len(rows)}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'type': type(exc).__name__, 'message': str(exc)}, indent=2))
        raise
    finally:
        group_stop(active)
        group_stop(server)
        group_stop(monitor)
        with _artifacts.open_file(RUN / 'gpu-after.txt', 'w') as log:
            subprocess.run(['nvidia-smi', '-q', '-i', GPU], stdout=log, stderr=subprocess.STDOUT)
        if rows:
            with _artifacts.open_file(RUN / 'analysis.log', 'w') as log:
                subprocess.run([str(BIN / 'python'), str(HERE / 'analyze.py'), str(RUN)], stdout=log, stderr=subprocess.STDOUT, env={**env, 'MPLCONFIGDIR': str(_artifacts.analysis_directory(RUN) / '.matplotlib-cache')}, check=True)
    print('Results:', RUN, flush=True)
if __name__ == '__main__':
    main()
