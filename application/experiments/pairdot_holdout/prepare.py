"""Freeze disjoint requests after routing freeze, before held-out execution."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import hashlib, json, os, random
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
from transformers import AutoTokenizer
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
source = ROOT / 'data/raw/ShareGPT_V3_unfiltered_cleaned_split.json'
excluded = json.loads(_artifacts.read_text(ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json'))
used = {x['id'] for x in excluded}
prompts = {x['conversations'][0]['value'] for x in excluded}
raw = json.loads(_artifacts.read_text(source))
random.Random(20261217).shuffle(raw)
tok = AutoTokenizer.from_pretrained(ROOT / '.cache/models/Qwen2.5-7B-Instruct', local_files_only=True)
selected = []
for item in raw:
    turns = item.get('conversations', [])
    if item.get('id') in used or len(turns) < 2 or turns[0].get('from') != 'human' or (turns[1].get('from') != 'gpt'):
        continue
    p, a = (turns[0].get('value'), turns[1].get('value'))
    if not isinstance(p, str) or not isinstance(a, str) or (not p.strip()) or (p in prompts):
        continue
    ids = tok.encode(p, add_special_tokens=False)
    out = len(tok.encode(a, add_special_tokens=False))
    if not (32 <= len(ids) <= 1024 and 16 <= out <= 512):
        continue
    selected.append({'id': item['id'], 'prompt_ids': ids, 'output_tokens': out, 'class': 'heldout_sharegpt'})
    used.add(item['id'])
    prompts.add(p)
    if len(selected) == 224:
        break
assert len(selected) == 224
rng = np.random.RandomState(20261217)
workloads = {'sharegpt_holdout128': {'requests': selected[:128], 'arrivals_s': [0.0] + np.cumsum(rng.exponential(1 / 12, 127)).tolist(), 'rate': 12}, 'burst_holdout96': {'requests': [{**r, 'output_tokens': 256, 'class': 'heldout_burst'} for r in selected[128:]], 'arrivals_s': [0.0] * 96, 'rate': 'burst'}}
warm = json.loads(_artifacts.read_text(ROOT / 'data/workloads/bf16_service/workloads.json'))['decode64']
workloads['decode64'] = warm
_artifacts.mkdir(ROOT / 'application/experiments/pairdot_holdout/data', parents=True, exist_ok=True)
_artifacts.write_text(ROOT / 'application/experiments/pairdot_holdout/data/workloads.json', json.dumps(workloads, indent=2))
manifest = {'seed': 20261217, 'source': str(source), 'development_ids_disjoint': True, 'development_prompt_text_disjoint': True, 'routing_sha256_before_selection': hashlib.sha256(_artifacts.read_bytes(ROOT / 'application/experiments/data/pairdot/routing.json')).hexdigest(), 'selected_ids': [r['id'] for r in selected], 'workloads': {k: {'requests': len(v['requests']), 'input_tokens': sum((len(r['prompt_ids']) for r in v['requests'])), 'output_tokens': sum((r['output_tokens'] for r in v['requests']))} for k, v in workloads.items() if k != 'decode64'}}
_artifacts.write_text(ROOT / 'application/experiments/pairdot_holdout/data/workload-manifest.json', json.dumps(manifest, indent=2))
print(json.dumps({k: v for k, v in manifest.items() if k != 'selected_ids'}, indent=2))
