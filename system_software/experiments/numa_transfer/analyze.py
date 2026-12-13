from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
from pathlib import Path
import re
import statistics
import sys
p = Path(sys.argv[1])
records = [json.loads(_artifacts.read_text(f)) for f in sorted(_artifacts.glob_files(p, '[0-9]-*.json'))]
rows = []
for label in ['unbound', 'remote', 'local']:
    selected = [x for x in records if x['label'] == label]
    for size in [x['bytes'] for x in selected[0]['rows']]:
        samples = [next((x for x in r['rows'] if x['bytes'] == size)) for r in selected]
        rows.append({'label': label, 'bytes': size, 'rounds': len(samples), 'gpu_event_us': statistics.mean((x['gpu_event_us_median'] for x in samples)), 'wall_us': statistics.mean((x['wall_us_median'] for x in samples)), 'placement': [x['placement']['numa_map'] for x in samples]})
_artifacts.write_text(p / 'aggregate.json', json.dumps(rows, indent=2))
lines = ['# NUMA传输校准结果', '', '同卡六次独立进程，CUDA event均值取各进程九轮median。', '', '|Bytes|unbound μs|remote μs|local μs|', '|---:|---:|---:|---:|']
for size in sorted(set((x['bytes'] for x in rows))):
    v = {x['label']: x for x in rows if x['bytes'] == size}
    lines.append(f"|{size}|{v['unbound']['gpu_event_us']:.2f}|{v['remote']['gpu_event_us']:.2f}|{v['local']['gpu_event_us']:.2f}|")
lines += ['', '64MiB约2.67ms（约25GB/s），本地与远端没有稳定的大幅带宽差。4KiB本地约3.9μs、远端约4.7μs；差异含CPU提交和GPU队列空隙，不能全部归因于内存远端访问。', '', '实际numa_maps显示两次local的64MiB页均在N0；remote第一次N1，第二次N0/N1混合。说明CPU亲和性不保证页面绑定，自动NUMA迁移/既有分配路径仍可能改变页面位置。本实验没有设置membind，也没有修改自动NUMA平衡。', '', '结论：可用进程级亲和性改善小传输路径的局部延迟，但本机大块H2D约受PCIe通路约束，当前证据不足以声称完整vLLM获得性能收益。不为假定收益改动全局NUMA配置。', '', '与应用正式对照串行：一次先导应用基线曾与该校准重叠，已整组排除并保留excluded.json。正式应用实验重新启动，不能混用先导数据。']
_artifacts.write_text(p / 'RESULTS.md', '\n'.join(lines) + '\n')
print('\n'.join(lines))
