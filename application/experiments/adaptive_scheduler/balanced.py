"""Second policy: causal request-shape pressure and bounded queue-age relief."""
import itertools
import time
from application.experiments.adaptive_scheduler.policy import BudgetController
from application.experiments.adaptive_scheduler.scheduler import MeasuredScheduler

class BalancedController(BudgetController):

    def set_context(self, pending_count, largest_prompt, oldest_age_ms):
        self.context = {'pending_prefills': pending_count, 'largest_prompt_tokens': largest_prompt, 'oldest_prefill_age_ms': oldest_age_ms}

    def choose(self, active_decodes):
        c = self.context
        heavy = c['largest_prompt_tokens'] * self.prefill_ms_per_token > self.target_ms
        pressure = active_decodes > 0 and c['pending_prefills'] >= 2 and heavy
        effective_target = self.target_ms + min(65.0, max(0, c['oldest_prefill_age_ms']) * 0.035)
        c.update(pressure_active=pressure, effective_target_ms=effective_target)
        if not pressure:
            return self.hard_max
        original = self.target_ms
        self.target_ms = effective_target
        try:
            return super().choose(active_decodes)
        finally:
            self.target_ms = original

class BalancedScheduler(MeasuredScheduler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = BalancedController(self.controller.hard_max, self.controller.target_ms)

    def schedule(self):
        now = time.time()
        pending = [r for r in itertools.chain(self.running, self.waiting) if r.num_computed_tokens < r.num_prompt_tokens]
        self.controller.set_context(len(pending), max((r.num_prompt_tokens for r in pending), default=0), max((max(0, now - r.arrival_time) * 1000 for r in pending), default=0))
        result = super().schedule()
        self.record.update(self.controller.context)
        return result
