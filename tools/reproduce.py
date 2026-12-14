"""Reproduce one optimization workflow or the complete study on one assigned GPU."""
import argparse
from datetime import datetime, timezone
import fcntl
from importlib import metadata
import json
import os
import re
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import artifacts


def catalog():
    return json.loads((ROOT / 'tools/reproduction.json').read_text())


def validate_catalog(workflows):
    experiments = json.loads((ROOT / 'tools/experiments.json').read_text())
    covered = {e for w in workflows.values() for e in w['covers']}
    if covered != set(experiments):
        raise ValueError(f'Workflow coverage mismatch: {covered ^ set(experiments)}')
    for name, workflow in workflows.items():
        for dependency in workflow.get('depends_on', []):
            if dependency not in workflows:
                raise ValueError(f'{name}: unknown dependency {dependency}')
        for step in workflow['steps']:
            path = (ROOT / step['script']).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f'{name}: invalid script {path}')
    execution_order(workflows, list(workflows))


def execution_order(workflows, selected):
    ordered, visiting = [], set()
    def visit(name):
        if name in visiting:
            raise ValueError(f'Cyclic workflow dependency: {name}')
        if name in ordered:
            return
        visiting.add(name)
        for dep in workflows[name].get('depends_on', []):
            visit(dep)
        visiting.remove(name)
        ordered.append(name)
    for name in selected:
        visit(name)
    return ordered


def preflight(workflows, order, gpu):
    """Check prepared local inputs; never install or download on the user's behalf."""
    errors = []
    model = ROOT / '.cache/models/Qwen2.5-7B-Instruct'
    # Some matrix scripts intentionally use the recorded default model path.
    for path in [model / 'config.json', model / 'tokenizer.json', model / 'model.safetensors.index.json',
                 ROOT / 'data/raw/gsm8k_test.jsonl',
                 ROOT / 'data/prepared/sharegpt/sharegpt_baseline.json',
                 ROOT / 'data/prepared/sharegpt/measured-requests.json',
                 ROOT / 'data/workloads/runtime_policies/workloads.json',
                 ROOT / 'data/workloads/bf16_service/workloads.json']:
        if not path.is_file():
            errors.append(f'Missing prepared input: {path}')
    if 'pairdot' in order and not (ROOT / 'data/raw/ShareGPT_V3_unfiltered_cleaned_split.json').is_file():
        errors.append('pairdot holdout preparation requires data/raw/ShareGPT_V3_unfiltered_cleaned_split.json')
    index = model / 'model.safetensors.index.json'
    if index.is_file():
        for shard in set(json.loads(index.read_text())['weight_map'].values()):
            if not (model / shard).is_file():
                errors.append(f'Missing model shard: {shard}')
    for package, version in [('vllm', '0.10.1'), ('torch', '2.7.1'), ('triton', '3.3.1')]:
        try:
            actual = metadata.version(package)
            if actual.split('+')[0] != version:
                errors.append(f'{package}: expected {version}, found {actual}')
        except metadata.PackageNotFoundError:
            errors.append(f'Missing package: {package}')
    for package in ('numpy', 'aiohttp', 'matplotlib', 'transformers', 'safetensors'):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            errors.append(f'Missing package: {package}')
    for command in {'vllm', 'nvidia-smi'} | {c for name in order for c in workflows[name]['requires']}:
        if not shutil.which(command):
            errors.append(f'Missing executable on PATH: {command}')
    for port in range(18880, 18895):
        try:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', port))
        except OSError:
            errors.append(f'Port {port} unavailable')
    if shutil.which('nvidia-smi'):
        try:
            processes = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
            if any(line.strip().isdigit() for line in processes.splitlines()):
                errors.append(f'GPU {gpu} has compute processes; use an assigned idle device')
        except subprocess.CalledProcessError:
            errors.append(f'Cannot query GPU {gpu}')
    if errors:
        raise RuntimeError('Preflight failed:\n' + '\n'.join(errors))


def new_run(folder, before):
    created = {p for p in folder.iterdir() if p.is_dir()} - before
    if len(created) != 1:
        raise RuntimeError(f'Expected exactly one new run in {folder}, found {len(created)}')
    trial = created.pop()
    failure = artifacts.artifact_file(trial / 'failure.json')
    status = artifacts.artifact_file(trial / 'status.json')
    if failure.exists():
        raise RuntimeError(f'Experiment failure: {failure}')
    if status.exists() and json.loads(status.read_text()).get('status') != 'completed':
        raise RuntimeError(f'Experiment incomplete: {status}')
    return trial


def run_workflow(name, workflow, gpu, session, state, save):
    experiments = json.loads((ROOT / 'tools/experiments.json').read_text())
    owner = workflow['covers'][0] if workflow['covers'] else 'microarchitecture/bf16_gemm'
    validation = ROOT / experiments[owner]['path'] / 'runs/validation' / session.name
    context = {'gpu': str(gpu), 'session': str(session), 'validation': str(validation)}
    env = dict(os.environ)
    # Prevent an interactive shell's old plan or optimization flags from changing the recipe.
    for key in list(env):
        if key.startswith(('EXPERIMENT_', 'VLLM_LOCAL_', 'VLLM_ADAPTIVE_', 'VLLM_CHANNEL_')) or key in ('VLLM_TEST_FORCE_FP8_MARLIN', 'GRAPH_DIAG_REFERENCE', 'GRAPH_CACHE_CENSUS'):
            env.pop(key)
    env.update(GPU_INDEX=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               VLLM_MODEL_PATH=str(ROOT / '.cache/models/Qwen2.5-7B-Instruct'),
               MPLCONFIGDIR=str(session / 'matplotlib-cache'))
    for index, spec in enumerate(workflow['steps']):
        script = ROOT / spec['script']
        command = ['bash' if script.suffix == '.sh' else sys.executable, str(script), *[x.format_map(context) for x in spec['args']]]
        step_env = {**env, **{k: v.format_map(context) for k, v in spec.get('env', {}).items()}}
        capture = spec.get('capture')
        folder = ROOT / capture['folder'] if capture else None
        before = {p for p in folder.iterdir() if p.is_dir()} if folder and folder.exists() else set()
        record = {'workflow': name, 'step': index, 'command': command, 'status': 'running'}
        state['steps'].append(record)
        save()
        print(f'[{name} {index + 1}/{len(workflow["steps"])}] {command}', flush=True)
        with (session / f'{name}-{index:02}.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, env=step_env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if folder:
            trial = new_run(folder, before)
            context[capture['as']] = str(trial)
            record['run'] = str(trial.relative_to(ROOT))
            artifacts.write_run_guides(trial)
        record['status'] = 'completed'
        save()
    if validation.exists():
        artifacts.write_run_guides(validation)
    # Refresh guides after postprocessing has added the analysis directory.
    for record in state['steps']:
        if record['workflow'] == name and 'run' in record:
            artifacts.write_run_guides(ROOT / record['run'])



def workflow_runs(workflow):
    """Find timestamp units without descending into raw records or compiler caches."""
    experiments = json.loads((ROOT / 'tools/experiments.json').read_text())
    units = set()
    for owner in workflow['covers'] or ['microarchitecture/bf16_gemm']:
        folder = ROOT / experiments[owner]['path'] / 'runs'
        if not folder.exists():
            continue
        for parent, directories, _ in os.walk(folder):
            if re.fullmatch(r'\d{8}T\d{6,12}Z', Path(parent).name):
                units.add(Path(parent))
                directories[:] = []
            else:
                directories[:] = [d for d in directories if d not in {'raw', 'analysis', 'triton-cache', '__pycache__'}]
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', default='list', help='all, workflow ID, or layer/experiment')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--dry-run', action='store_true', help='Print ordered recipes without GPU checks or execution')
    parser.add_argument('--check', action='store_true', help='Only validate local environment and inputs')
    parser.add_argument('--resume', type=Path, help='Resume session state; restart interrupted workflow, skip completed workflows')
    args = parser.parse_args()
    workflows = catalog()
    validate_catalog(workflows)
    if args.target == 'list':
        for name, item in workflows.items():
            print(f'{name}: {item["title"]}; prerequisites={item.get("depends_on", [])}; covers={item["covers"]}')
        return
    selected = list(workflows) if args.target == 'all' else [args.target]
    if args.target not in workflows and args.target != 'all':
        selected = [name for name, w in workflows.items() if args.target in w['covers']]
        if not selected:
            parser.error('Unknown target; run without arguments to list')
    order = execution_order(workflows, selected)
    if args.dry_run:
        print(json.dumps({name: workflows[name] for name in order}, ensure_ascii=False, indent=2))
        return
    if args.gpu is None or args.gpu < 0:
        parser.error('--gpu must identify an assigned GPU')
    lock_path = ROOT / '.cache/reproduction.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another reproduction process is active in this checkout')
        preflight(workflows, order, args.gpu)
        if args.check:
            print('Preflight passed; no experiment started')
            return
        if args.resume:
            state_path = args.resume.resolve()
            state = json.loads(state_path.read_text())
            if state['order'] != order or state['gpu'] != args.gpu or state['recipes'] != workflows:
                parser.error('Resume requires the same recipe definitions, target order and GPU')
            session = state_path.parent
        else:
            session = ROOT / '.cache/reproduction' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            session.mkdir(parents=True)
            state_path = session / 'state.json'
            state = {'order': order, 'gpu': args.gpu, 'recipes': workflows, 'completed': [], 'steps': []}
        def save():
            temporary = state_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(state_path)
        print(f'Session state: {state_path}', flush=True)
        state['status'] = 'running'
        save()
        try:
            for name in order:
                if name in state['completed']:
                    continue
                state['current'] = name
                save()
                before = workflow_runs(workflows[name])
                try:
                    run_workflow(name, workflows[name], args.gpu, session, state, save)
                finally:
                    outputs = workflow_runs(workflows[name]) - before
                    state.setdefault('outputs', {}).setdefault(name, []).extend(str(p.relative_to(ROOT)) for p in sorted(outputs))
                    for trial in outputs:
                        artifacts.write_run_guides(trial)
                    save()
                state['completed'].append(name)
                save()
            state['status'] = 'completed'
        except BaseException as error:
            state.update(status='failed', error=f'{type(error).__name__}: {error}')
            if state['steps'] and state['steps'][-1]['status'] == 'running':
                state['steps'][-1]['status'] = 'failed'
            save()
            raise
        save()
        print(f'Completed {len(order)} workflows. State: {state_path}', flush=True)


if __name__ == '__main__':
    main()
