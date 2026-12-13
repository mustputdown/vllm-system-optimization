#!/usr/bin/env python3
"""Check current source syntax, experiment entries and local Markdown links."""
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".cache", ".git", ".venv", "__pycache__", "overlay", "build"}


def is_current(path):
    return not any(
        part in EXCLUDED or part == "runs" or part.endswith(("-runs", "-probes"))
        for part in path.relative_to(ROOT).parts
    )


def main():
    catalog = json.loads((ROOT / 'tools/experiments.json').read_text()).values()
    actual = {
        str(path.relative_to(ROOT))
        for layer in ("application", "system_software", "microarchitecture")
        for path in (ROOT / layer / "experiments").iterdir()
        if path.is_dir() and path.name not in {"__pycache__", "data"}
    }
    listed = {row["path"] for row in catalog}
    if actual != listed:
        raise ValueError(f"Experiment catalog mismatch: {actual ^ listed}")
    for row in catalog:
        directory = ROOT / row["path"]
        if not (directory / "README.md").is_file():
            raise ValueError(f"Missing experiment guide: {directory}")
        runs = directory / "runs"
        if runs.exists():
            timestamp_runs = [
                path for path in runs.rglob("*")
                if path.is_dir() and re.fullmatch(r"\d{8}T\d{6,12}Z", path.name)
            ]
            for trial in timestamp_runs:
                if not (trial / "raw/README.md").is_file():
                    raise ValueError(f"Missing raw-data guide: {trial}")
                analysis = trial / "analysis"
                if analysis.exists() and not (analysis / "README.md").is_file():
                    raise ValueError(f"Missing analysis-data guide: {trial}")
        for step in row['steps']:
            entry = directory / step
            if entry.parent != directory or not entry.is_file():
                raise ValueError(f'Missing or foreign experiment step: {entry}')
    for config in ROOT.glob("*/experiments/*/experiment.json"):
        for name in ("run.py", "analyze.py"):
            if not (config.parent / name).is_file():
                raise ValueError(f"Missing local service entry: {config.parent / name}")
        for plan_file in config.parent.glob("*plan*.json"):
            plan = json.loads(plan_file.read_text())
            for phase in plan["phases"]:
                if "service" not in phase or "scheduler_cls" not in phase:
                    raise ValueError(f"Missing local service configuration: {plan_file}")
    # Concrete optimization dispatch and fixed study data do not belong in common/.
    for source in (ROOT / "common").glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"(?:application|system_software|microarchitecture)/experiments/", node.value):
                    raise ValueError(f"Experiment-specific dependency in common: {source}")
    count = 0
    for top in ("common", "application", "system_software", "microarchitecture", "tools", "tests"):
        for path in (ROOT / top).rglob("*.py"):
            if is_current(path):
                ast.parse(path.read_text(), filename=str(path))
                count += 1
    errors = []
    links = 0
    for path in ROOT.rglob("*.md"):
        if any(part in {".cache", ".git", ".venv", "build", "__pycache__", "report"} for part in path.relative_to(ROOT).parts):
            continue
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" in target or target.startswith("#"):
                continue
            resolved = path.parent / target.split("#")[0]
            if resolved.resolve().is_relative_to(ROOT / "report"):
                continue
            if not resolved.exists():
                errors.append(f"{path.relative_to(ROOT)} -> {target}")
            links += 1
    if errors:
        raise ValueError("Broken local links:\n" + "\n".join(errors))
    print(json.dumps({"experiments": len(catalog), "python_files": count, "local_links": links}, indent=2))


if __name__ == "__main__":
    main()
