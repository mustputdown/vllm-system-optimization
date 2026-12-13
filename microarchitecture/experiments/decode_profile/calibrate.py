"""Device-local approximate ceilings; no hardware performance counters."""
from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[3]))
from common import artifacts as _artifacts
import json
import sys
from pathlib import Path
import torch

def timed(operation, repeats=30):
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends):
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    values = sorted((s.elapsed_time(e) for s, e in zip(starts, ends)))
    return {'median_ms': values[len(values) // 2], 'min_ms': values[0], 'max_ms': values[-1]}

def main():
    torch.cuda.set_device(0)
    info = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'gemm': []}
    a = torch.empty(256 * 1024 * 1024, dtype=torch.bfloat16, device='cuda')
    b = torch.empty_like(a)
    a.fill_(1)
    result = timed(lambda: b.copy_(a))
    result['read_plus_write_GB_s'] = 2 * a.numel() * a.element_size() / (result['median_ms'] / 1000) / 1000000000.0
    info['device_copy'] = result
    del a, b
    torch.cuda.empty_cache()
    for label, size in [('large_square', (8192, 8192, 8192)), *[(f'mlp_up_b{batch}', (batch, 3584, 37888)) for batch in (1, 32, 128)], *[(f'mlp_down_b{batch}', (batch, 18944, 3584)) for batch in (1, 32, 128)]]:
        batch, k, n = size
        x = torch.randn(batch, k, dtype=torch.bfloat16, device='cuda')
        w = torch.randn(n, k, dtype=torch.bfloat16, device='cuda')
        y = torch.empty(batch, n, dtype=torch.bfloat16, device='cuda')
        result = timed(lambda: torch.mm(x, w.T, out=y))
        result.update(name=label, batch=batch, k=k, n=n, TFLOP_s=2 * batch * k * n / (result['median_ms'] / 1000) / 1000000000000.0, effective_weight_GB_s=2 * k * n / (result['median_ms'] / 1000) / 1000000000.0, arithmetic_intensity=2 * batch * k * n / (2 * (k * n + batch * k + batch * n)))
        info['gemm'].append(result)
        del x, w, y
        torch.cuda.empty_cache()
    _artifacts.write_text(Path(sys.argv[1]), json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
if __name__ == '__main__':
    main()
