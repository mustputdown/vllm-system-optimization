"""Controlled streaming batches; profiling results stay separate from performance."""
import asyncio
import json
import time
import aiohttp

async def run_batch(base, prompt_ids, batch, output_tokens, profile=False):
    gate = asyncio.Event()
    all_first = asyncio.Event()
    first_ids = set()
    finished = set()
    results = [None] * batch
    windows = {}
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:

        async def request(index):
            await gate.wait()
            start = time.perf_counter()
            first = None
            usage = None
            chunks = 0
            async with session.post(base + '/v1/completions', json={'model': 'qwen-baseline', 'prompt': prompt_ids, 'max_tokens': output_tokens, 'temperature': 0, 'ignore_eos': True, 'stream': True, 'stream_options': {'include_usage': True}}) as response:
                if response.status != 200:
                    raise RuntimeError(await response.text())
                async for line in response.content:
                    if not line.startswith(b'data: '):
                        continue
                    raw = line[6:].strip()
                    if raw == b'[DONE]':
                        break
                    data = json.loads(raw)
                    if data.get('error'):
                        raise RuntimeError(str(data['error']))
                    if data.get('usage'):
                        usage = data['usage']
                    if data.get('choices') and data['choices'][0].get('text'):
                        chunks += 1
                        if first is None:
                            first = time.perf_counter()
                            first_ids.add(index)
                            if len(first_ids) == batch:
                                all_first.set()
            end = time.perf_counter()
            if first is None or usage is None or usage['prompt_tokens'] != len(prompt_ids) or (usage['completion_tokens'] != output_tokens):
                raise RuntimeError(f'Invalid request usage {index}: {usage}')
            results[index] = {'ttft_s': first - start, 'latency_s': end - start, 'tpot_s': (end - first) / (output_tokens - 1), 'usage': usage, 'text_chunks': chunks}
            finished.add(index)

        async def capture():
            await asyncio.wait_for(all_first.wait(), timeout=60)
            await asyncio.sleep(0.25)
            windows['completed_before_start'] = len(finished)
            windows['start_request_wall_s'] = time.time()
            async with session.post(base + '/start_profile') as response:
                if response.status != 200:
                    raise RuntimeError('Profiler start failed: ' + await response.text())
            windows['start_ack_wall_s'] = time.time()
            await asyncio.sleep(3)
            windows['stop_request_wall_s'] = time.time()
            windows['completed_before_stop'] = len(finished)
            async with session.post(base + '/stop_profile') as response:
                if response.status != 200:
                    raise RuntimeError('Profiler stop failed: ' + await response.text())
            windows['stop_ack_wall_s'] = time.time()
        tasks = [asyncio.create_task(request(i)) for i in range(batch)]
        if profile:
            tasks.append(asyncio.create_task(capture()))
        start = time.perf_counter()
        gate.set()
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=180)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    duration = time.perf_counter() - start
    return {'batch': batch, 'input_tokens': len(prompt_ids), 'output_tokens_per_request': output_tokens, 'profile': profile, 'duration_s': duration, 'output_token_throughput': batch * output_tokens / duration, 'requests': results, 'capture_window': windows, 'pure_decode_capture': not profile or (windows['completed_before_start'] == 0 and windows['completed_before_stop'] == 0)}

async def run_mixed(base, requests, rate=16, seed=20261209):
    """Capture the real mixed prefill/decode path; stop admissions before trace flush."""
    import numpy as np
    rng = np.random.RandomState(seed)
    stop_admissions = asyncio.Event()
    tasks, outputs, windows = ([], [], {})
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:

        async def request(item):
            started = time.perf_counter()
            first = None
            usage = None
            async with session.post(base + '/v1/completions', json={'model': 'qwen-baseline', 'prompt': item['prompt'], 'max_tokens': item['output_tokens'], 'temperature': 0, 'ignore_eos': True, 'stream': True, 'stream_options': {'include_usage': True}}) as response:
                if response.status != 200:
                    raise RuntimeError(await response.text())
                async for line in response.content:
                    if not line.startswith(b'data: '):
                        continue
                    raw = line[6:].strip()
                    if raw == b'[DONE]':
                        break
                    value = json.loads(raw)
                    if value.get('error'):
                        raise RuntimeError(str(value['error']))
                    if value.get('usage'):
                        usage = value['usage']
                    if value.get('choices') and value['choices'][0].get('text') and (first is None):
                        first = time.perf_counter()
            if first is None or usage is None or usage['prompt_tokens'] != item['input_tokens'] or (usage['completion_tokens'] != item['output_tokens']):
                raise RuntimeError(f"Mixed request validation failed: {item['id']}, {usage}")
            outputs.append({'id': item['id'], 'usage': usage, 'ttft_s': first - started, 'latency_s': time.perf_counter() - started})

        async def capture():
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                async with session.get(base + '/metrics') as response:
                    raw = await response.text()
                running = sum((float(x.rsplit(' ', 1)[1]) for x in raw.splitlines() if x.startswith('vllm:num_requests_running{')))
                if running >= 80 and len(tasks) >= 120:
                    windows['running_at_trigger'] = running
                    windows['admitted_at_trigger'] = len(tasks)
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError('Mixed profiling trigger not reached')
            windows['start_request_wall_s'] = time.time()
            async with session.post(base + '/start_profile') as response:
                if response.status != 200:
                    raise RuntimeError('Mixed profiler start failed')
            windows['start_ack_wall_s'] = time.time()
            await asyncio.sleep(3)
            stop_admissions.set()
            windows['admitted_at_stop'] = len(tasks)
            windows['completed_at_stop'] = len(outputs)
            windows['stop_request_wall_s'] = time.time()
            async with session.post(base + '/stop_profile') as response:
                if response.status != 200:
                    raise RuntimeError('Mixed profiler stop failed')
            windows['stop_ack_wall_s'] = time.time()
        capture_task = asyncio.create_task(capture())
        try:
            for item in requests:
                if capture_task.done() and capture_task.exception():
                    raise capture_task.exception()
                if stop_admissions.is_set():
                    break
                tasks.append(asyncio.create_task(request(item)))
                try:
                    await asyncio.wait_for(stop_admissions.wait(), timeout=float(rng.exponential(1 / rate)))
                except asyncio.TimeoutError:
                    pass
            await asyncio.wait_for(asyncio.gather(*tasks, capture_task), timeout=180)
        finally:
            for task in [*tasks, capture_task]:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, capture_task, return_exceptions=True)
    return {'profile': True, 'workload': 'mixed_sharegpt_16rps', 'rate': rate, 'seed': seed, 'admitted': len(tasks), 'completed': len(outputs), 'capture_window': windows, 'requests': outputs, 'admission_stopped_before_flush': True, 'capture_condition_valid': windows.get('running_at_trigger', 0) >= 80 and len(outputs) == len(tasks)}
