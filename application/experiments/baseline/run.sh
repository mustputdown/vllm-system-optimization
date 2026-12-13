#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
bench="$root/application/experiments/baseline"
data="$root/data/prepared/sharegpt"
common="$root/common"
env_bin=$(dirname "$(command -v python)")
model=${VLLM_MODEL_PATH:-"$root/.cache/models/Qwen2.5-7B-Instruct"}
dataset="$data/sharegpt_baseline.json"
gpu=${GPU_INDEX:?Set GPU_INDEX to a GPU assigned to you}
port=${PORT:-18880}

if [[ ! -f "$dataset" ]]; then
  echo "Prepare the dataset first: $env_bin/python $root/data/prepare_sharegpt.py" >&2
  exit 2
fi
if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
  echo "GPU_INDEX must be a nonnegative integer" >&2
  exit 2
fi
gpu_state=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu") || {
  echo "GPU access unavailable; run from the GPU-enabled environment" >&2
  exit 2
}
used=$(cut -d, -f1 <<< "$gpu_state" | tr -d ' ')
util=$(cut -d, -f2 <<< "$gpu_state" | tr -d ' ')
if (( used >= 1024 || util >= 20 )); then
  echo "GPU $gpu is busy (used=${used}MiB, util=${util}%); refusing shared-server benchmark" >&2
  exit 2
fi
if ! "$env_bin/python" - "$port" <<'PY'
import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
finally:
    s.close()
PY
then
  echo "Port $port is unavailable; choose another PORT" >&2
  exit 2
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
run_root="$bench/runs/$stamp"
run="$run_root/raw"
mkdir -p "$run"
cp "$data/manifest.json" "$run/dataset_manifest.json"
cp "$bench/run.sh" "$run/run-script.sh"
cp "$bench/README.md" "$run/protocol.md"
cp "$data/measured-requests.json" "$run/measured-requests.json"
echo "Run directory: $run_root"
"$env_bin/python" -m pip freeze > "$run/pip-freeze.txt"
nvidia-smi -q -i "$gpu" > "$run/gpu-before.txt"
sha256sum "$model"/model-*.safetensors > "$run/model-sha256.txt"
lscpu > "$run/cpu.txt"
uname -a > "$run/kernel.txt"
{
  echo "gpu_index=$gpu"
  echo "port=$port"
  echo "model=$model"
  echo "dataset=$dataset"
  echo "started_utc=$stamp"
  "$env_bin/python" --version
  "$env_bin/vllm" --version
} > "$run/environment.txt"

export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"$env_bin/vllm" serve "$model" --served-model-name qwen-baseline --host 127.0.0.1 --port "$port" --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.80 --no-enable-prefix-caching --generation-config vllm > "$run/server.log" 2>&1 &
server_pid=$!
"$env_bin/python" "$common/monitor.py" "$gpu" "$server_pid" "$run/gpu-telemetry.jsonl" &
monitor_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  nvidia-smi -q -i "$gpu" > "$run/gpu-after.txt" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "vLLM exited during startup; inspect $run/server.log" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if (( ! ready )); then
  echo "vLLM startup timed out; inspect $run/server.log" >&2
  exit 1
fi

# Warm up separately so initialization does not enter measured runs.
"$env_bin/vllm" bench serve --backend vllm --model "$model" --served-model-name qwen-baseline --host 127.0.0.1 --port "$port" --dataset-name sharegpt --dataset-path "$dataset" --ignore-eos --temperature 0 --num-prompts 20 --request-rate 1 --seed 20261209 > "$run/warmup.log" 2>&1
for rate in 1 2 4; do
  for rep in 1 2 3; do
    name="rate-${rate}_rep-${rep}"
    echo "Starting $name at $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -i "$gpu" > "$run/$name.gpu-before.csv"
    "$env_bin/vllm" bench serve --backend vllm --model "$model" --served-model-name qwen-baseline --host 127.0.0.1 --port "$port" --dataset-name sharegpt --dataset-path "$dataset" --ignore-eos --temperature 0 --num-prompts 100 --request-rate "$rate" --seed 20261209 --metric-percentiles 50,95,99 --percentile-metrics ttft,tpot,e2el --save-result --save-detailed --result-dir "$run" --result-filename "$name.json" > "$run/$name.log" 2>&1
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -i "$gpu" > "$run/$name.gpu-after.csv"
  done
done
"$env_bin/python" "$bench/validate.py" "$run_root"
MPLCONFIGDIR="$run_root/analysis/.matplotlib-cache" "$env_bin/python" "$root/application/experiments/baseline/summarize.py" "$run_root"
echo "Results: $run"
