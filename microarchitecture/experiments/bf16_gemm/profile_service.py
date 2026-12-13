"""Separate, serving-level CUDA traces. Never count profiler latency as speedup."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import asyncio, datetime, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.process import group_stop
from common.resources import gpu_empty, check_gpu_ownership
from microarchitecture.experiments.decode_profile.workload import run_batch
GPU = os.environ['GPU_INDEX']
PORT = int(os.environ.get('PORT', '18888'))
BASE = f'http://127.0.0.1:{PORT}'
HERE = Path(__file__).resolve().parent
RUN = _artifacts.raw_directory(HERE / 'runs/service-traces' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
BIN = Path(sys.executable).parent

def main():
    _artifacts.mkdir(RUN, parents=True)
    print(RUN, flush=True)
    ids = json.loads(_artifacts.read_text(ROOT / 'application/experiments/bf16_matrix/data/workloads.json'))['decode64']['requests'][0]['prompt_ids']
    server = None
    try:
        for label, enabled in [('baseline', False), ('tuned', True), ('baseline_restore', False)]:
            gpu_empty()
            out = RUN / label
            _artifacts.mkdir(out)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(ROOT / 'application/experiments/source_bf16_gemm/overlay') + os.pathsep + str(ROOT), 'VLLM_LOCAL_BF16_GEMM': '1' if enabled else '0', 'VLLM_TORCH_PROFILER_DIR': str(out / 'traces'), 'VLLM_TORCH_PROFILER_WITH_STACK': '0', 'VLLM_TORCH_PROFILER_RECORD_SHAPES': '0', 'VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY': '0'}
            command = [str(BIN / 'vllm'), 'serve', str(ROOT / '.cache/models/Qwen2.5-7B-Instruct'), '--served-model-name', 'qwen-baseline', '--host', '127.0.0.1', '--port', str(PORT), '--dtype', 'bfloat16', '--max-model-len', '4096', '--gpu-memory-utilization', '0.9', '--max-num-batched-tokens', '2048', '--no-enable-prefix-caching', '--generation-config', 'vllm']
            _artifacts.write_text(out / 'command.json', json.dumps(command, indent=2))
            with _artifacts.open_file(out / 'server.log', 'w') as f:
                server = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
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
                raise TimeoutError('Server start timeout')
            asyncio.run(run_batch(BASE, ids, 8, 64))
            for rep in range(1, 4 if enabled else 3):
                check_gpu_ownership(server.pid)
                d = asyncio.run(run_batch(BASE, ids, 128, 384, profile=False))
                _artifacts.write_text(out / f'performance-{rep}.json', json.dumps(d, indent=2))
                print(label, 'unprofiled', rep, 'token/s', d['output_token_throughput'], flush=True)
            if label != 'baseline_restore':
                d = asyncio.run(run_batch(BASE, ids, 128, 384, profile=True))
                assert d['pure_decode_capture']
                check_gpu_ownership(server.pid)
                _artifacts.write_text(out / 'profile.json', json.dumps(d, indent=2))
            group_stop(server)
            server = None
            time.sleep(2)
        _artifacts.write_text(RUN / 'status.json', json.dumps({'status': 'completed', 'profile_windows_diagnostic_only': True, 'unprofiled_runs': 7, 'batch': 128, 'gpu': GPU, 'development_followup': True}, indent=2))
    finally:
        group_stop(server)
    print('Finished', RUN, flush=True)
if __name__ == '__main__':
    main()
