"""Full GSM8K test split, deterministic decoding and explicit numeric-answer parsing."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from common import artifacts as _artifacts
import argparse
import asyncio
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import time
import aiohttp

def number(text):
    matches = re.findall('####\\s*\\$?\\s*([-+]?\\d[\\d,]*(?:\\.\\d+)?)', text)
    if not matches:
        return None
    try:
        return str(Decimal(matches[-1].replace(',', '')).normalize())
    except InvalidOperation:
        return None

async def evaluate(base, data, output):
    semaphore = asyncio.Semaphore(64)
    results = [None] * len(data)
    started = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=64)) as session:

        async def request(index, item):
            async with semaphore:
                question = item['question'] + '\nSolve the problem. End your final answer with #### followed by the numeric answer.'
                async with session.post(base + '/v1/chat/completions', json={'model': 'qwen-baseline', 'messages': [{'role': 'user', 'content': question}], 'temperature': 0, 'seed': 20261209, 'max_tokens': 512}) as response:
                    raw = await response.json()
                    if response.status != 200:
                        raise RuntimeError(str(raw))
                text = raw['choices'][0]['message']['content']
                pred, expected = (number(text), number(item['answer']))
                if expected is None:
                    raise RuntimeError('Ground truth parsing failed')
                results[index] = {'index': index, 'question': item['question'], 'expected': expected, 'prediction': pred, 'correct': pred == expected, 'text': text, 'finish_reason': raw['choices'][0]['finish_reason'], 'usage': raw['usage']}
                if sum((x is not None for x in results)) % 100 == 0:
                    print('GSM8K completed', sum((x is not None for x in results)), '/', len(data), flush=True)
        tasks = [asyncio.create_task(request(i, x)) for i, x in enumerate(data)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    elapsed = time.perf_counter() - started
    tokens = sum((x['usage']['completion_tokens'] for x in results))
    record = {'n': len(results), 'correct': sum((x['correct'] for x in results)), 'accuracy': sum((x['correct'] for x in results)) / len(results), 'format_failures': sum((x['prediction'] is None for x in results)), 'length_finishes': sum((x['finish_reason'] == 'length' for x in results)), 'duration_s': elapsed, 'output_tokens': tokens, 'output_token_throughput': tokens / elapsed, 'settings': {'temperature': 0, 'seed': 20261209, 'max_tokens': 512, 'concurrency': 64, 'parser': 'last #### numeric answer; no fallback'}, 'requests': results}
    _artifacts.write_text(output, json.dumps(record, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != 'requests'}), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    data = [json.loads(x) for x in _artifacts.read_text(a.dataset).splitlines()]
    asyncio.run(evaluate(a.base, data, a.output))
