"""Experimental source extension over vLLM's real Scheduler implementation."""
import json
import os
from pathlib import Path
import time
from vllm.v1.core.sched.scheduler import Scheduler
from application.experiments.adaptive_scheduler.policy import BudgetController

class MeasuredScheduler(Scheduler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adaptive = os.environ.get('VLLM_ADAPTIVE_BUDGET') == '1'
        self.controller = BudgetController(self.max_num_scheduled_tokens, float(os.environ.get('VLLM_STEP_TARGET_MS', '35')))
        if self.adaptive:
            if self.parallel_config.pipeline_parallel_size != 1 or self.parallel_config.tensor_parallel_size != 1 or self.vllm_config.speculative_config or self.connector:
                raise ValueError('This prototype is validated for synchronous single-GPU text generation only')
            if self.scheduler_config.async_scheduling or self.policy.name != 'FCFS':
                raise ValueError('Prototype requires synchronous FCFS scheduler')
        self.log = open(Path(os.environ['VLLM_POLICY_LOG']), 'w', buffering=1024 * 1024)
        self.steps = 0

    def schedule(self):
        self.started = time.perf_counter()
        active = sum((r.num_computed_tokens >= r.num_prompt_tokens for r in self.running))
        hard = self.controller.hard_max
        cap = self.controller.choose(active) if self.adaptive else hard
        if self.adaptive:
            self.running.sort(key=lambda r: r.num_computed_tokens < r.num_prompt_tokens)
        self.max_num_scheduled_tokens = cap
        try:
            output = super().schedule()
        finally:
            self.max_num_scheduled_tokens = hard
        assert output.total_num_scheduled_tokens <= cap <= hard
        prefill = 0
        for req_id, n in output.num_scheduled_tokens.items():
            req = self.requests[req_id]
            before = req.num_computed_tokens - n
            prefill += min(n, max(0, req.num_prompt_tokens - before))
        self.record = {'wall_time': time.time(), 'cap': cap, 'active_decodes': active, 'prefill_tokens': prefill, 'decode_tokens': output.total_num_scheduled_tokens - prefill, 'total_tokens': output.total_num_scheduled_tokens, 'running': len(self.running), 'waiting': len(self.waiting), 'adaptive': self.adaptive, 'decode_ms_estimate': self.controller.decode_ms, 'prefill_ms_per_token_estimate': self.controller.prefill_ms_per_token}
        return output

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        step_ms = (time.perf_counter() - self.started) * 1000
        r = self.record
        r['step_ms'] = step_ms
        if self.adaptive:
            self.controller.observe(step_ms, r['prefill_tokens'], r['decode_tokens'])
        self.log.write(json.dumps(r) + '\n')
        self.steps += 1
        if self.steps % 64 == 0:
            self.log.flush()
        return result
