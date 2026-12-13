from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
import random
from pathlib import Path
from policy import BudgetController
rng = random.Random(20261210)
checks = 0
for hard in [256, 512, 2048, 4096]:
    c = BudgetController(hard)
    for _ in range(10000):
        active = rng.randrange(0, min(256, hard) + 1)
        cap = c.choose(active)
        assert active <= cap <= hard
        if not active:
            assert cap == hard
        p = rng.randrange(0, cap + 1)
        c.observe(rng.uniform(5, 200), p, cap - p)
        assert 0.002 <= c.prefill_ms_per_token <= 0.5 and c.decode_ms > 0
        checks += 1
a, b = (BudgetController(4096), BudgetController(4096))
for step, p, d in [(20, 0, 64), (80, 2048, 64), (25, 128, 80), (30, 0, 80)]:
    a.observe(step, p, d)
    b.observe(step, p, d)
    assert a.choose(80) == b.choose(80)
result = {'bounds_checks': checks, 'all_passed': True, 'seed': 20261210, 'scope': 'controller invariants; real scheduler integration is a separate experiment'}
_artifacts.mkdir((Path(__file__).resolve().parent / 'runs/validation/unit-results.json').parent, parents=True, exist_ok=True)
_artifacts.write_text(Path(__file__).resolve().parent / 'runs/validation/unit-results.json', json.dumps(result, indent=2))
print(result)
