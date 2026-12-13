"""Serial baseline/candidate diagnostics; instrumented times are not speedups."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import asyncio, datetime, hashlib, json, os, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from common.resources import gpu_empty, check_gpu_ownership
from common.benchmark import run as bench
from common.provenance import record_source_hashes
from microarchitecture.experiments.decode_profile.workload import run_mixed
GPU = os.environ['GPU_INDEX']
PORT = int(os.environ.get('PORT', '18886'))
BASE = f'http://127.0.0.1:{PORT}'
BIN = Path(sys.executable).parent
HERE = Path(__file__).resolve().parent
RUN = _artifacts.raw_directory(HERE / 'runs' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

def endpoint(name):
    request = urllib.request.Request(BASE + '/' + name, data=b'', method='POST')
    with urllib.request.urlopen(request, timeout=180) as response:
        assert response.status == 200

def main():
    gpu_empty()
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('127.0.0.1', PORT))
    _artifacts.mkdir(RUN, parents=True)
    print(RUN, flush=True)
    record_source_hashes(_artifacts.raw_directory(RUN))
    workload_path = ROOT / 'data/workloads/bf16_service/workloads.json'
    workloads = json.loads(_artifacts.read_text(workload_path))
    work = workloads['sharegpt512']
    _artifacts.write_bytes(RUN / 'workloads.json', _artifacts.read_bytes(workload_path))
    record_source_hashes(RUN, sources=[*HERE.glob('*.py'), *(ROOT / 'application/experiments/matrix_census').rglob('*.py')])
    _artifacts.copy2(ROOT / 'application/experiments/matrix_census/source-manifest.json', RUN / 'instrumentation/source-manifest.json')
    _artifacts.write_text(RUN / 'environment.json', json.dumps({'gpu': GPU, 'port': PORT, 'workload_sha256': hashlib.sha256(_artifacts.read_bytes(workload_path)).hexdigest(), 'diagnostic_only': True, 'formal_reference': 'application/experiments/pairdot/runs/20261211T071724Z/analysis/summary.json', 'method': 'real executor shapes, stream-ordered markers, full-workload CUDA-only trace, separate short CPU trace'}, indent=2))
    for name, command in [('pip-freeze.txt', [str(BIN / 'python'), '-m', 'pip', 'freeze']), ('gpu-before.txt', ['nvidia-smi', '-q', '-i', GPU])]:
        with _artifacts.open_file(RUN / name, 'w') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    server = monitor = None
    try:
        for label, enabled, full in [('baseline', False, False), ('optimized', True, False), ('full_baseline', False, True), ('full_optimized', True, True)]:
            gpu_empty()
            out = RUN / label
            _artifacts.mkdir(out)
            _artifacts.write_text(out / 'phase.json', json.dumps({'pairdot': enabled, 'bf16_tuned': enabled, 'full_graph_requested': full}, indent=2))
            control = out / 'control.txt'
            _artifacts.write_text(control, 'census')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(ROOT / 'application/experiments/matrix_census/overlay') + os.pathsep + str(ROOT), 'VLLM_MATRIX_CENSUS': '1', 'VLLM_LOCAL_BF16_FUSION': '1' if enabled else '0', 'VLLM_LOCAL_BF16_GEMM': '1' if enabled else '0', 'VLLM_CENSUS_MODEL': 'pairdot', 'VLLM_CENSUS_CONTROL': str(control), 'VLLM_CENSUS_LOG': str(out / 'steps.jsonl'), 'VLLM_CENSUS_CPU_TRACE': str(out / 'cpu-traces'), 'VLLM_TORCH_PROFILER_DIR': str(out / 'cuda-traces'), 'VLLM_TORCH_PROFILER_WITH_STACK': '0', 'VLLM_TORCH_PROFILER_RECORD_SHAPES': '0', 'VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY': '0'}
            command = [str(BIN / 'vllm'), 'serve', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct'), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--max-num-batched-tokens', '2048', '--no-enable-prefix-caching', '--generation-config', 'vllm']
            if full:
                command += ['--compilation-config', json.dumps({'cudagraph_mode': 'FULL_AND_PIECEWISE'})]
            _artifacts.write_text(out / 'command.json', json.dumps(command, indent=2))
            print('Starting', label, flush=True)
            with _artifacts.open_file(out / 'server.log', 'w') as f:
                server = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            monitor = subprocess.Popen([str(BIN / 'python'), str(ROOT / 'common/monitor.py'), GPU, str(server.pid), str(out / 'gpu-telemetry.jsonl')], start_new_session=True)
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError('Server exited: ' + str(out / 'server.log'))
                check_gpu_ownership(server.pid)
                try:
                    with urllib.request.urlopen(BASE + '/health', timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError('Server startup')
            warm = {'requests': [{**workloads['decode64']['requests'][0], 'id': f'warm{i}', 'output_tokens': 64} for i in range(8)], 'arrivals_s': [0.0] * 8}
            asyncio.run(bench(BASE, warm))
            server_text = _artifacts.read_text(out / 'server.log')
            if enabled:
                assert 'PAIRDOT_FROZEN' in server_text and 'BF16_TUNED_GEMM' in server_text
            if full:
                assert 'Capturing CUDA graphs (decode, FULL)' in server_text
            for mode in ['census', 'cuda']:
                _artifacts.write_text(control, mode)
                endpoint('start_profile')
                check_gpu_ownership(server.pid)
                d = asyncio.run(bench(BASE, work))
                d['diagnostic_only'] = True
                d['mode'] = mode
                endpoint('stop_profile')
                check_gpu_ownership(server.pid)
                _artifacts.write_text(out / f'{mode}-requests.json', json.dumps(d, indent=2))
                print(label, mode, 'completed', d['completed'], 'diagnostic_seconds', d['duration_s'], flush=True)
                if mode == 'cuda':
                    subprocess.run([str(BIN / 'python'), str(ROOT / 'microarchitecture/experiments/matrix_coverage/analyze.py'), str(RUN), '--phase', label], check=True)
            _artifacts.write_text(control, 'cpu')
            requests = [{'id': r['id'], 'prompt': r['prompt_ids'], 'input_tokens': len(r['prompt_ids']), 'output_tokens': r['output_tokens']} for r in work['requests']]
            d = asyncio.run(run_mixed(BASE, requests))
            assert d['capture_condition_valid']
            check_gpu_ownership(server.pid)
            _artifacts.write_text(out / 'cpu-requests.json', json.dumps(d, indent=2))
            print(label, 'short CPU trace completed', flush=True)
            group_stop(server)
            server = None
            group_stop(monitor)
            monitor = None
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'formal_performance_runs': 0, 'diagnostic_only': True}, indent=2))
    except BaseException as exc:
        _artifacts.write_text(RUN / 'failure.json', json.dumps({'error': repr(exc)}, indent=2))
        raise
    finally:
        group_stop(server)
        group_stop(monitor)
    print('Finished', RUN, flush=True)
if __name__ == '__main__':
    main()
