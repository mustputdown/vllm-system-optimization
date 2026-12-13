"""Render py-spy folded stacks without external plotting dependencies."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
from collections import Counter
import csv
import html
import json
from pathlib import Path
import sys
run = Path(sys.argv[1])
root = {'name': 'all sampled threads', 'count': 0, 'children': {}}
inclusive, exclusive = (Counter(), Counter())
stacks = []
for line in _artifacts.read_text(run / 'stacks.folded').splitlines():
    if not line.strip() or line.startswith('#'):
        continue
    stack, n = line.rsplit(' ', 1)
    n = int(n)
    frames = stack.split(';')
    stacks.append((frames, n))
    root['count'] += n
    for name in set(frames):
        inclusive[name] += n
    exclusive[frames[-1]] += n
    node = root
    for name in frames:
        node = node['children'].setdefault(name, {'name': name, 'count': 0, 'children': {}})
        node['count'] += n
if not root['count']:
    raise RuntimeError('No samples')
with _artifacts.open_file(run / 'functions.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['frame', 'inclusive_samples', 'leaf_samples', 'inclusive_pct_all_thread_samples'])
    for name, n in inclusive.most_common():
        writer.writerow([name, n, exclusive[name], 100 * n / root['count']])
height = (max((len(s) for s, n in stacks)) + 2) * 20 + 50
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="{height}" viewBox="0 0 1500 {height}">', '<style>text{font:11px monospace}rect:hover{stroke:black;stroke-width:1}</style>', '<rect width="100%" height="100%" fill="white"/>', f"""<text x="10" y="20">Python stacks: {root['count']} active-thread observations; 49 Hz / 20 s; width is samples, not elapsed time.</text>"""]

def draw(node, x, width, level):
    y = height - 30 - level * 20
    name, n = (node['name'], node['count'])
    color = f'hsl({sum(map(ord, name)) % 48},85%,70%)'
    tip = html.escape(f"{name} | {n} samples | {100 * n / root['count']:.2f}% of all thread observations")
    svg.append(f'<g><title>{tip}</title><rect x="{x:.3f}" y="{y}" width="{max(0, width - 0.3):.3f}" height="19" fill="{color}"/>')
    label = name.split('site-packages/')[-1]
    label = label[:max(0, int(width / 6.7) - 1)]
    if width > 15:
        svg.append(f'<text x="{x + 2:.3f}" y="{y + 13}">{html.escape(label)}</text>')
    svg.append('</g>')
    for child in sorted(node['children'].values(), key=lambda c: c['name']):
        w = width * child['count'] / n
        draw(child, x, w, level + 1)
        x += w
draw(root, 0, 1500, 0)
svg.append('</svg>')
_artifacts.write_text(run / 'flamegraph.svg', '\n'.join(svg))
_artifacts.write_text(run / 'flamegraph.html', '<!doctype html><meta charset="utf-8"><title>vLLM Python flame graph</title><p>Hover to inspect frames. Python-only active-thread observations, not CPU cycles. Native execution can appear at its Python caller. Thread/process totals have different denominators.</p>' + '\n'.join(svg))
_artifacts.write_text(run / 'stack-summary.json', json.dumps({'observations': root['count'], 'unique_stacks': len(stacks), 'top_leaf_frames': exclusive.most_common(30), 'top_inclusive_frames': inclusive.most_common(40)}, indent=2))
print(json.dumps({'observations': root['count'], 'top_leaf_frames': exclusive.most_common(15)}, indent=2))
