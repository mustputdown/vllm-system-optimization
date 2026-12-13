"""Execute a frozen service experiment using explicit experiment-local paths."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import asyncio
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from common.proc import thread_scheduler, topology
from common.resources import gpu_empty, check_gpu_ownership, metrics, own_processes
from common.benchmark import run as bench
from common.provenance import record_source_hashes
from common.datasets import experiment_inputs

def run_experiment(here):
    experiment_dir = Path(here).resolve()
    bin_dir = Path(sys.executable).parent
    gpu_index = os.environ['GPU_INDEX']
    port = int(os.environ.get('PORT', '18880'))
    base_url = f'http://127.0.0.1:{port}'
    model_path = Path(os.environ.get('VLLM_MODEL_PATH', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct')))
    run_dir = _artifacts.raw_directory(Path(os.environ.get('EXPERIMENT_OUTPUT', str(experiment_dir / 'runs'))) / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    gpu_empty()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', port))
    analyzer = experiment_dir / 'analyze.py'
    _artifacts.mkdir(run_dir, parents=True)
    print('Run directory:', run_dir, flush=True)
    plan_path = Path(os.environ.get('EXPERIMENT_PLAN', str(experiment_dir / 'plan.json')))
    plan = json.loads(_artifacts.read_text(plan_path))
    inputs = experiment_inputs(experiment_dir)
    workloads = json.loads(_artifacts.read_text(inputs.workloads))
    _artifacts.copy2(inputs.workloads, run_dir / 'workloads.json')
    _artifacts.copy2(inputs.manifest, run_dir / 'workload-manifest.json')
    _artifacts.copy2(plan_path, run_dir / 'plan.json')
    record_source_hashes(run_dir, sources=[*experiment_dir.glob('*.py'), *[ROOT / p for p in plan['source_files']]])
    if plan.get('reference_run'):
        reference = Path(plan['reference_run'])
        if not json.loads(_artifacts.read_text(reference / 'status.json'))['status'] == 'completed':
            raise RuntimeError("Experiment validation failed: json.loads((reference / 'status.json').read_text())['status'] == 'completed'")
        if not json.loads(_artifacts.read_text(reference / 'environment.json'))['gpu'] == gpu_index:
            raise RuntimeError("Experiment validation failed: json.loads((reference / 'environment.json').read_text())['gpu'] == gpu_index")
        if not json.loads(_artifacts.read_text(reference / 'environment.json'))['workloads_sha256'] == hashlib.sha256(_artifacts.read_bytes(inputs.workloads)).hexdigest():
            raise RuntimeError("Experiment validation failed: json.loads((reference / 'environment.json').read_text())['workloads_sha256'] == hashlib.sha256(inputs.workloads.read_bytes()).hexdigest()")
        _artifacts.write_text(run_dir / 'reference.json', json.dumps({'path': str(reference), 'phase': plan.get('reference_phase', 'baseline_after'), 'reference_only_not_new_measurements': True}, indent=2))
    _artifacts.write_text(run_dir / 'sched_schedstats.txt', Path('/proc/sys/kernel/sched_schedstats').read_text())
    for item in plan.get('capture_files', []):
        _artifacts.copy2(ROOT / item['source'], run_dir / item['destination'])
    base_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu_index,
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'PYTHONPATH': str(ROOT)}
    for name, command in [('pip-freeze.txt', [str(bin_dir / 'python'), '-m', 'pip', 'freeze']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', gpu_index]), ('topology.txt', ['nvidia-smi', 'topo', '-m']), ('cpu.txt', ['lscpu'])]:
        with _artifacts.open_file(run_dir / name, 'w') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    _artifacts.write_text(run_dir / 'environment.json', json.dumps({'gpu': gpu_index, 'port': port, 'pid': os.getpid(), 'workloads_sha256': hashlib.sha256(_artifacts.read_bytes(inputs.workloads)).hexdigest(), 'performance_profiler': False, 'compiler_cache_root': base_env.get('VLLM_CACHE_ROOT', 'default; actual path in server.log')}, indent=2))
    server = monitor = active = None
    rows = []
    try:
        for phase in plan['phases']:
            gpu_empty()
            out = run_dir / phase['name']
            _artifacts.mkdir(out)
            service = phase['service']
            substitutions = {'repo': str(ROOT), 'raw': str(run_dir), 'phase': str(out)}
            env = {**base_env, **{k: str(v).format(**substitutions)
                   for k, v in service['environment'].items()}}
            env['PYTHONPATH'] = os.pathsep.join([str(ROOT / service['overlay']), str(ROOT)])
            command = [str(bin_dir / 'vllm'), 'serve', str(model_path), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(port), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--no-enable-prefix-caching', '--generation-config', 'vllm', '--max-num-batched-tokens', str(phase['budget']), '--scheduler-cls', phase['scheduler_cls']]
            if phase.get('quantization'):
                command += ['--quantization', phase['quantization']]
            if phase.get('compilation_config'):
                command += ['--compilation-config', json.dumps(phase['compilation_config'])]
            if phase.get('affinity'):
                command = ['taskset', '--cpu-list', ','.join(map(str, phase['affinity']))] + command
            _artifacts.write_text(out / 'server-command.json', json.dumps(command, indent=2))
            print('Starting', phase['name'], flush=True)
            with _artifacts.open_file(out / 'server.log', 'w') as log:
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            monitor = subprocess.Popen([str(bin_dir / 'python'), str(ROOT / 'common/monitor.py'), gpu_index, str(server.pid), str(out / 'gpu-telemetry.jsonl')], start_new_session=True)
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError('Server exited; inspect ' + str(out / 'server.log'))
                check_gpu_ownership(server.pid)
                try:
                    with urllib.request.urlopen(base_url + '/health', timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError('Startup timeout')
            source_log = _artifacts.read_text(out / 'server.log')
            for marker in service['startup_markers']:
                if marker not in source_log:
                    raise RuntimeError(f'Requested source did not activate: {marker}')
            warm = {'requests': [{'id': 'warm', 'class': 'warm', 'prompt_ids': workloads['decode64']['requests'][0]['prompt_ids'], 'output_tokens': 64} for _ in range(8)], 'arrivals_s': [0.0] * 8}
            asyncio.run(bench(base_url, warm))
            _artifacts.write_text(out / 'process-topology.json', json.dumps(topology(own_processes(server.pid)), indent=2))
            for rep in range(1, phase.get('repeats', plan['repeats']) + 1):
                for name in plan['workloads']:
                    check_gpu_ownership(server.pid)
                    time.sleep(1)
                    raw, before = metrics()
                    if not (not before['num_requests_running'] and (not before['num_requests_waiting'])):
                        raise RuntimeError("Experiment validation failed: not before['num_requests_running'] and (not before['num_requests_waiting'])")
                    prefix = out / f'{name}-rep{rep}'
                    _artifacts.write_text(prefix.with_suffix('.before.prom'), raw)
                    own_before = own_processes(server.pid)
                    sched_before = thread_scheduler(own_before)
                    window_start = time.time()
                    result = asyncio.run(bench(base_url, workloads[name]))
                    window_end = time.time()
                    own_after = own_processes(server.pid)
                    sched_after = thread_scheduler(own_after)
                    check_gpu_ownership(server.pid)
                    time.sleep(1)
                    raw, after = metrics()
                    _artifacts.write_text(prefix.with_suffix('.after.prom'), raw)
                    result.update(phase=phase['name'], workload=name, repeat=rep, window_start=window_start, window_end=window_end, preemptions=after['num_preemptions_total'] - before['num_preemptions_total'], process_before=own_before, process_after=own_after, thread_schedstat_before=sched_before, thread_schedstat_after=sched_after)
                    _artifacts.write_text(prefix.with_suffix('.json'), json.dumps(result, indent=2))
                    row = {k: result[k] for k in ['phase', 'workload', 'repeat', 'completed', 'duration_s', 'output_token_throughput', 'max_admission_lag_s', 'preemptions']}
                    row.update(result['summaries']['all'])
                    rows.append(row)
                    _artifacts.write_text(run_dir / 'progress.json', json.dumps(rows, indent=2))
                    print('Finished', json.dumps(row), flush=True)
            if phase.get('quality'):
                protocol = plan['quality_protocol']
                qcommand = [str(bin_dir / 'python'), str(ROOT / protocol['script']), base_url, str(ROOT / protocol['dataset']), str(out / 'gsm8k.json')]
                with _artifacts.open_file(out / 'quality.log', 'w') as log:
                    active = subprocess.Popen(qcommand, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    deadline = time.monotonic() + 600
                    while active.poll() is None:
                        if time.monotonic() > deadline:
                            raise TimeoutError('Quality timeout')
                        check_gpu_ownership(server.pid)
                        time.sleep(3)
                    if active.returncode:
                        raise RuntimeError('Quality failed')
                    active = None
                q = json.loads(_artifacts.read_text(out / 'gsm8k.json'))
                if q['n'] != protocol['questions']:
                    raise RuntimeError("Experiment validation failed: q['n'] == 1319")
                print('Finished quality', phase['name'], q['correct'], '/', q['n'], flush=True)
            group_stop(server)
            server = None
            group_stop(monitor)
            monitor = None
            time.sleep(2)
        _artifacts.write_text(run_dir / 'status.json', json.dumps({'status': 'completed', 'runs': len(rows), 'completed_requests': sum((x['completed'] for x in rows))}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(run_dir / 'failure.json', json.dumps({'error': repr(exc)}, indent=2))
        raise
    finally:
        group_stop(active)
        group_stop(server)
        group_stop(monitor)
        if rows:
            subprocess.run([str(bin_dir / 'python'), str(analyzer), str(run_dir)], check=True)
    print('Finished', run_dir, flush=True)
