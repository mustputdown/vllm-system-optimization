from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
tokenizer = AutoTokenizer.from_pretrained(ROOT / '.cache/models/Qwen2.5-7B-Instruct', local_files_only=True)
data = ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'
ordered = json.loads(_artifacts.read_text(data))
random.Random(20261209).shuffle(ordered)
lengths = {x['id']: x for x in json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/lengths.json'))}
seed = 20261210
rng = np.random.RandomState(seed)
workloads = {}
requests = []
for item in ordered[:128]:
    l = lengths[item['id']]
    ids = tokenizer.encode(item['conversations'][0]['value'], add_special_tokens=False)
    assert len(ids) == l['input_tokens']
    requests.append({'id': item['id'], 'class': 'sharegpt', 'prompt_ids': ids, 'output_tokens': l['reference_output_tokens']})
workloads['sharegpt128'] = {'requests': requests, 'arrivals_s': [0.0] + np.cumsum(rng.exponential(1 / 16, len(requests) - 1)).tolist(), 'rate': 16}
source = tokenizer.encode(ordered[0]['conversations'][0]['value'], add_special_tokens=False)

def prompt(n):
    return (source * ((n + len(source) - 1) // len(source)))[:n]
requests = [{'id': f'decode-{i}', 'class': 'decode', 'prompt_ids': prompt(256), 'output_tokens': 384} for i in range(64)]
workloads['decode64'] = {'requests': requests, 'arrivals_s': [0.0] * len(requests), 'rate': 'burst'}
requests = []
for i in range(96):
    long = 32 <= i < 48
    requests.append({'id': f'shift-{i}', 'class': 'long_prefill' if long else 'short_decode', 'prompt_ids': prompt(3072 if long else 64), 'output_tokens': 64 if long else 384})
workloads['phase_shift96'] = {'requests': requests, 'arrivals_s': [0.0] + np.cumsum(rng.exponential(1 / 16, len(requests) - 1)).tolist(), 'rate': 16}
manifest = {'seed': seed, 'source_sha256': hashlib.sha256(_artifacts.read_bytes(data)).hexdigest(), 'derived': True, 'notes': 'ShareGPT fixed seeded subset; other workloads synthetic token-length stress, repeated source IDs; not natural long-context quality data.', 'workloads': {name: {'count': len(w['requests']), 'input_tokens': sum((len(x['prompt_ids']) for x in w['requests'])), 'output_tokens': sum((x['output_tokens'] for x in w['requests'])), 'classes': sorted(set((x['class'] for x in w['requests'])))} for name, w in workloads.items()}}
_artifacts.mkdir(ROOT / 'data/workloads/runtime_policies', parents=True, exist_ok=True)
_artifacts.write_text(ROOT / 'data/workloads/runtime_policies/workloads.json', json.dumps(workloads, indent=2))
_artifacts.write_text(ROOT / 'data/workloads/runtime_policies/workload-manifest.json', json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
