"""Execute original/patched BlockTable classes on CPU with random state changes."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import ast
import json
from pathlib import Path
import random
import torch
import numpy as np
HERE = Path(__file__).resolve().parent

def load(p):
    tree = ast.parse(_artifacts.read_text(p))
    cls = next((x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'BlockTable'))
    ns = {'np': np, 'torch': torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(p), 'exec'), ns)
    return ns['BlockTable']
a = load(HERE / 'overlay/baseline_block_table.py')(16, 32, 256, 4096, False, torch.device('cpu'))
b = load(HERE / 'overlay/block_table.py')(16, 32, 256, 4096, False, torch.device('cpu'))
rng = random.Random(20261210)
counts = {}
checks = 0
for step in range(4000):
    op = rng.choice(['add', 'append', 'move', 'swap', 'clear', 'idle', 'idle', 'deferred'])
    i, j = (rng.randrange(32), rng.randrange(32))
    if op == 'add':
        ids = [rng.randrange(10000) for _ in range(rng.randrange(0, 80))]
        a.add_row(ids, i)
        b.add_row(ids, i)
    elif op in ['append', 'deferred']:
        if a.num_blocks_per_row[i] < 245:
            ids = [rng.randrange(10000) for _ in range(rng.randrange(1, 8))]
            a.append_row(ids, i)
            b.append_row(ids, i)
    elif op == 'move':
        a.move_row(i, j)
        b.move_row(i, j)
    elif op == 'swap':
        a.swap_row(i, j)
        b.swap_row(i, j)
    elif op == 'clear':
        a.clear()
        b.clear()
    counts[op] = counts.get(op, 0) + 1
    n = rng.randrange(0, 33) if op == 'deferred' else 32
    a.commit_block_table(n)
    b.commit_block_table(n)
    assert torch.equal(a.block_table[:n], b.block_table[:n]), (step, op, n)
    assert np.array_equal(a.num_blocks_per_row, b.num_blocks_per_row)
    checks += 1
a.commit_block_table(32)
b.commit_block_table(32)
assert torch.equal(a.block_table, b.block_table)
result = {'steps': checks, 'seed': 20261210, 'operations': counts, 'all_equal': True, 'scope': 'real BlockTable classes, CPU tensors; GPU integration measured separately'}
_artifacts.mkdir(HERE / 'runs/validation', parents=True, exist_ok=True)
_artifacts.write_text(HERE / 'runs/validation/unit-results.json', json.dumps(result, indent=2))
print(result)
