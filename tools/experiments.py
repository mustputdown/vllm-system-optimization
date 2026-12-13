"""List and execute experiment-local steps through a single orchestration entry."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def catalog():
    return json.loads((ROOT / 'tools/experiments.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', help='layer/experiment; omit to list all')
    parser.add_argument('--step', help='Local executable basename, e.g. analyze.py')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--dry-run', action='store_true')
    # Parse the explicit separator ourselves so --gpu and --step remain dispatcher options.
    arguments = sys.argv[1:]
    forwarded = []
    if '--' in arguments:
        index = arguments.index('--'); forwarded = arguments[index + 1:]; arguments = arguments[:index]
    args = parser.parse_args(arguments)
    records = catalog()
    if args.experiment is None:
        for name, item in records.items():
            print(name + ': ' + item['purpose'])
        return
    if args.experiment not in records:
        parser.error('Unknown experiment; run without arguments to list')
    item = records[args.experiment]
    if args.step is None:
        print(json.dumps(item, ensure_ascii=False, indent=2)); return
    if args.step not in item['steps']:
        parser.error('Unknown executable step; inspect the experiment first')
    script = ROOT / item['path'] / args.step
    command = ['bash' if script.suffix == '.sh' else sys.executable, str(script), *forwarded]
    if args.dry_run:
        print(json.dumps({'command': command, 'cwd': str(ROOT), 'GPU_INDEX': args.gpu}, ensure_ascii=False)); return
    env = dict(os.environ)
    if args.gpu is not None:env['GPU_INDEX'] = str(args.gpu)
    subprocess.run(command, cwd=ROOT, env=env, check=True)

if __name__ == '__main__':
    main()
