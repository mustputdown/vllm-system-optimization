from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import difflib
import hashlib
import importlib.metadata
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert importlib.metadata.version('vllm') == '0.10.1'
p = Path(importlib.metadata.distribution('vllm').locate_file('vllm/v1/worker/block_table.py'))
a = _artifacts.read_text(p)
b = a
anchor = '        self.device = device\n'
b = b.replace(anchor, anchor + '        self._dirty_lo = max_num_reqs\n        self._dirty_hi = 0\n', 1)
anchor = '        self.block_table_np[row_idx, start:start + num_blocks] = block_ids\n'
b = b.replace(anchor, anchor + '        self._mark_dirty(row_idx, row_idx + 1)\n', 1)
anchor = '        self.num_blocks_per_row[tgt] = num_blocks\n'
b = b.replace(anchor, anchor + '        self._mark_dirty(tgt, tgt + 1)\n', 1)
anchor = '        self.block_table_np[[src, tgt]] = self.block_table_np[[tgt, src]]\n'
b = b.replace(anchor, anchor + '        self._mark_dirty(min(src, tgt), max(src, tgt) + 1)\n', 1)
old = '    def commit_block_table(self, num_reqs: int) -> None:\n        self.block_table[:num_reqs].copy_(self.block_table_cpu[:num_reqs],\n                                          non_blocking=True)\n'
new = '    def _mark_dirty(self, lo: int, hi: int) -> None:\n        self._dirty_lo = min(self._dirty_lo, lo)\n        self._dirty_hi = max(self._dirty_hi, hi)\n\n    def commit_block_table(self, num_reqs: int) -> None:\n        # Preserve tensor identity (CUDA graph pointers), copy only dirty rows.\n        # A contiguous hull keeps the number of copy launches at most one.\n        lo, hi = self._dirty_lo, min(self._dirty_hi, num_reqs)\n        if lo < hi:\n            self.block_table[lo:hi].copy_(self.block_table_cpu[lo:hi],\n                                         non_blocking=True)\n        # Retain pending modifications outside the currently active prefix.\n        if self._dirty_hi <= num_reqs:\n            self._dirty_lo, self._dirty_hi = self.max_num_reqs, 0\n        else:\n            self._dirty_lo = max(self._dirty_lo, num_reqs)\n'
assert old in b
b = b.replace(old, new, 1)
anchor = '        self.block_table_cpu.fill_(0)\n'
b = b.replace(anchor, anchor + '        self._dirty_lo, self._dirty_hi = self.max_num_reqs, 0\n', 1)
assert b != a
_artifacts.write_text(HERE / 'overlay/baseline_block_table.py', a)
_artifacts.write_text(HERE / 'overlay/block_table.py', b)
_artifacts.write_text(HERE / 'block_table.patch', ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile='vllm/v1/worker/block_table.py', tofile='vllm/v1/worker/block_table.py')))
_artifacts.write_text(HERE / 'source-manifest.json', json.dumps({'vllm': '0.10.1', 'source': str(p), 'baseline_sha256': hashlib.sha256(a.encode()).hexdigest(), 'patched_sha256': hashlib.sha256(b.encode()).hexdigest()}, indent=2))
