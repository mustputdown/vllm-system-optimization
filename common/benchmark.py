from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import asyncio
import hashlib
import json
import time
import aiohttp
import numpy as np

async def run(base, workload):
    results = [None] * len(workload['requests'])
    started = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=180)) as session:

        async def request(i, item, arrival):
            await asyncio.sleep(max(0, started + arrival - time.perf_counter()))
            sent = time.perf_counter()
            first = None
            usage = None
            text = []
            async with session.post(base + '/v1/completions', json={'model': 'qwen-baseline', 'prompt': item['prompt_ids'], 'max_tokens': item['output_tokens'], 'temperature': 0, 'ignore_eos': True, 'seed': 20261210, 'stream': True, 'stream_options': {'include_usage': True}}) as response:
                if response.status != 200:
                    raise RuntimeError(await response.text())
                async for line in response.content:
                    if not line.startswith(b'data: '):
                        continue
                    raw = line[6:].strip()
                    if raw == b'[DONE]':
                        break
                    d = json.loads(raw)
                    if d.get('error'):
                        raise RuntimeError(d['error'])
                    if d.get('usage'):
                        usage = d['usage']
                    if d.get('choices'):
                        value = d['choices'][0].get('text', '')
                        text.append(value)
                        if value and first is None:
                            first = time.perf_counter()
            end = time.perf_counter()
            if first is None or usage is None or usage['prompt_tokens'] != len(item['prompt_ids']) or (usage['completion_tokens'] != item['output_tokens']):
                raise RuntimeError(f"Work mismatch: {item['id']} {usage}")
            content = ''.join(text)
            results[i] = {'id': item['id'], 'class': item['class'], 'arrival_s': arrival, 'sent_s': sent - started, 'admission_lag_s': sent - started - arrival, 'ttft_ms': 1000 * (first - sent), 'tpot_ms': 1000 * (end - first) / (item['output_tokens'] - 1), 'e2e_ms': 1000 * (end - sent), 'usage': usage, 'text': content, 'text_sha256': hashlib.sha256(content.encode()).hexdigest()}
        await asyncio.gather(*(request(i, item, t) for i, (item, t) in enumerate(zip(workload['requests'], workload['arrivals_s']))))
    duration = time.perf_counter() - started
    summaries = {}
    for label in ['all'] + sorted(set((x['class'] for x in results))):
        rows = results if label == 'all' else [x for x in results if x['class'] == label]
        summaries[label] = {'count': len(rows), **{f'{stat}_{metric}': float(np.percentile([x[metric] for x in rows], q)) for stat, q in [('p50', 50), ('p95', 95), ('p99', 99)] for metric in ['ttft_ms', 'tpot_ms', 'e2e_ms']}}
    return {'completed': len(results), 'duration_s': duration, 'output_token_throughput': sum((x['usage']['completion_tokens'] for x in results)) / duration, 'max_admission_lag_s': max((x['admission_lag_s'] for x in results)), 'summaries': summaries, 'requests': results, 'validated': True}
