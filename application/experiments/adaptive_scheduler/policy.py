"""Causal feedback controller; never reads future output lengths or workload labels."""
from dataclasses import dataclass

@dataclass
class BudgetController:
    hard_max: int
    target_ms: float = 35.0
    min_prefill: int = 128
    decode_ms: float = 16.0
    prefill_ms_per_token: float = 0.025
    updates: int = 0

    def choose(self, active_decodes):
        if not active_decodes:
            return self.hard_max
        room = max(0, self.hard_max - active_decodes)
        estimated = int(max(0, self.target_ms - self.decode_ms) / self.prefill_ms_per_token)
        prefill = min(room, max(min(self.min_prefill, room), estimated))
        prefill = max(min(self.min_prefill, room), prefill // 64 * 64)
        return min(self.hard_max, max(active_decodes, active_decodes + prefill))

    def observe(self, step_ms, prefill_tokens, decode_tokens):
        if prefill_tokens:
            sample = max(0.002, min(0.5, (step_ms - self.decode_ms) / prefill_tokens))
            self.prefill_ms_per_token = 0.8 * self.prefill_ms_per_token + 0.2 * sample
        elif decode_tokens:
            self.decode_ms = 0.8 * self.decode_ms + 0.2 * step_ms
        self.updates += 1
