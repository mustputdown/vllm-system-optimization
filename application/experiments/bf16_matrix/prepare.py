from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import hashlib, json, random
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
data = ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'
ordered = json.loads(_artifacts.read_text(data))
random.Random(20261209).shuffle(ordered)
lengths = {x['id']: x for x in json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/lengths.json'))}
tok = AutoTokenizer.from_pretrained(ROOT / '.cache/models/Qwen2.5-7B-Instruct', local_files_only=True)
requests = []
for x in ordered:
    ids = tok.encode(x['conversations'][0]['value'], add_special_tokens=False)
    l = lengths[x['id']]
    assert len(ids) == l['input_tokens']
    requests.append({'id': x['id'], 'class': 'sharegpt', 'prompt_ids': ids, 'output_tokens': l['reference_output_tokens']})
rng = np.random.RandomState(20261209)
old = json.loads(_artifacts.read_text(ROOT / 'data/workloads/runtime_policies/workloads.json'))
workloads = {'sharegpt512': {'requests': requests, 'arrivals_s': [0.0] + np.cumsum(rng.exponential(1 / 16, 511)).tolist(), 'rate': 16}, 'decode1': {'requests': [{**old['decode64']['requests'][0], 'id': 'single-decode', 'class': 'single_decode'}], 'arrivals_s': [0.0], 'rate': 'single'}, **{k: old[k] for k in ['decode64', 'phase_shift96']}}
assert sum((len(x['prompt_ids']) for x in requests)) == 106457 and sum((x['output_tokens'] for x in requests)) == 118431
manifest = {'source_sha256': hashlib.sha256(_artifacts.read_bytes(data)).hexdigest(), 'full_sharegpt': True, 'seed': 20261209, 'workloads': {name: {'requests': len(w['requests']), 'input_tokens': sum((len(x['prompt_ids']) for x in w['requests'])), 'output_tokens': sum((x['output_tokens'] for x in w['requests']))} for name, w in workloads.items()}}
_artifacts.mkdir(ROOT / 'application/experiments/bf16_matrix/data', parents=True, exist_ok=True)
_artifacts.write_text(ROOT / 'application/experiments/bf16_matrix/data/workloads.json', json.dumps(workloads, indent=2))
_artifacts.write_text(ROOT / 'application/experiments/bf16_matrix/data/workload-manifest.json', json.dumps(manifest, indent=2))
print(manifest)
