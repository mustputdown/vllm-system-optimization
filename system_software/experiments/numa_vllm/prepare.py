"""Prepare this run's allowed local NUMA affinity and explicit service reference."""
from pathlib import Path
import argparse
import json
import os
import subprocess


def prepare(reference, gpu):
    directory = Path(__file__).resolve().parent
    topology = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)
    gpu_row = next(row for row in topology.splitlines() if row.startswith(f'GPU{gpu}\t'))
    node = int(gpu_row.split()[-2])
    available = []
    for part in Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip().split(','):
        if '-' in part:
            first, last = map(int, part.split('-'))
            available.extend(range(first, last + 1))
        else:
            available.append(int(part))
    cpus = [cpu for cpu in available if cpu in os.sched_getaffinity(0)][:4]
    if not cpus:
        raise RuntimeError('No allowed CPU on the GPU-local NUMA node')
    plan = json.loads((directory / 'plan.json').read_text())
    plan['reference_run'] = str(reference.resolve())
    plan['phases'][0]['affinity'] = cpus
    destination = directory / 'followup-plan.json'
    destination.write_text(json.dumps(plan, indent=2) + '\n')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    print(prepare(args.reference, args.gpu))
