"""Prepare compact, sourced analysis products for this experiment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.analysis import AnalysisInputs
import argparse
import statistics


def build(run):
    inputs = AnalysisInputs(run)
    from collections import defaultdict
    import re
    folded=inputs.read_text('stacks.folded')
    root={'n':0,'children':{}}
    leaves=defaultdict(int)
    for line in folded.splitlines():
        stack,count=line.rsplit(' ',1); count=int(count)
        if 'VLLM::EngineCore' not in stack: continue
        frames=stack.split(';')
        start=next((i for i,f in enumerate(frames) if f.startswith('step (')), None)
        if start is None:
            frames=['other EngineCore path']+frames[-2:]
            start=0
        frames=frames[start:]
        # Keep the complete subtree below EngineCore.step, disambiguating source modules.
        labels=[]
        for frame in frames:
            name=frame.split(' (')[0]
            mod=re.search(r'/([^/]+)\.py:(\d+)\)',frame)
            labels.append(name+(' ['+mod[1]+':'+mod[2]+']' if mod else ''))
        root['n']+=count;node=root
        for label in labels:
            node=node['children'].setdefault(label,{'n':0,'children':{}});node['n']+=count
        leaves[labels[-1]]+=count
    sync = sum(n for name, n in leaves.items() if 'gpu_model_runner:1733' in name)
    inputs.write("stack-distribution.json", {"root": root, "leaves": dict(leaves), "sync_samples": sync, "total_samples": root["n"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run root containing raw/ and analysis/")
    build(parser.parse_args().run)
