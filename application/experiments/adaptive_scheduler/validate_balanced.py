from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import ast, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from application.experiments.adaptive_scheduler.policy import BudgetController
p = Path(__file__).with_name('balanced.py')
cls = next((x for x in ast.parse(_artifacts.read_text(p)).body if isinstance(x, ast.ClassDef) and x.name == 'BalancedController'))
ns = {'BudgetController': BudgetController}
exec(compile(ast.Module(body=[cls], type_ignores=[]), str(p), 'exec'), ns)
C = ns['BalancedController']
rng = random.Random(20261210)
for hard in [256, 512, 2048, 4096]:
    c = C(hard)
    for _ in range(10000):
        d = rng.randrange(0, min(hard, 256) + 1)
        c.set_context(rng.randrange(0, 100), rng.randrange(0, 4096), rng.uniform(0, 20000))
        b = c.choose(d)
        assert d <= b <= hard
        assert 35 <= c.context['effective_target_ms'] <= 100
        c.observe(rng.uniform(5, 200), rng.randrange(0, b + 1), d)
c = C(4096)
c.set_context(64, 256, 10000)
assert c.choose(32) == 4096
c.set_context(1, 3072, 10000)
assert c.choose(32) == 4096
c.set_context(16, 3072, 0)
early = c.choose(64)
c.set_context(16, 3072, 2000)
assert c.choose(64) >= early
result = {'checks': 40000, 'all_passed': True, 'hypothesis': 'shape gate avoids small-prefill overchunking; age feedback relieves admission delay', 'post_v1_revision': True}
_artifacts.mkdir((p.parent / 'runs/validation/balanced-unit-results.json').parent, parents=True, exist_ok=True)
_artifacts.write_text(p.parent / 'runs/validation/balanced-unit-results.json', json.dumps(result, indent=2))
print(result)
