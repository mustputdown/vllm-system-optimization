"""Storage contract for one experiment run.

Public launchers and processors identify a run by its timestamp directory.
Measurement records live in raw/ and offline products in analysis/. Routing is
deterministic by artifact role; no legacy layout lookup is performed.
"""
from pathlib import Path
import re
import json
import shutil

DERIVED_NAMES = {
    "aggregate.json", "aggregate.csv", "summary.csv", "audit.json",
    "step-summary.json", "cpu-and-classes.json", "text-diagnostics.json",
    "comparison.json", "quality-comparison.json", "validation.json",
    "source-audit.json", "text-agreement.json", "intervention.json",
    "kv-capacity.json", "change-point.json", "load-summary.csv",
    "controller-model-diagnostics.json", "trace-summary.json",
    "runtime-summary.json", "runtime-analysis.json", "analysis.json",
    "analysis-initial-unresolved.json", "cpu-analysis.json",
    "compiler-variants.json", "launch-resources.json", "weight-traffic-model.json",
    "performance.csv", "functions.csv", "stack-summary.json", "evidence.json",
    "final-checks.json", "postprocess-provenance.json", "channel-summary.json",
    "combined-activation-proof.json", "REPORT.md", "RESULTS.md",
    "LOAD_RESULTS.md", "INDEX.md", "summary.json",
}
ROOT = Path(__file__).resolve().parents[1]


def is_derived(path):
    path = Path(path)
    return (
        path.name in DERIVED_NAMES
        or path.name.endswith((".validation.json", ".trace-summary.json"))
        or path.name.startswith("kernels-batch-")
        or path.name == "matrix-shapes.csv"
        or path.name == "analysis.log"
        or path.suffix in {".png", ".svg", ".html"}
        or "compiler-proof" in path.parts
    )


def locate_run(path):
    """Return (run root, relative artifact) for a timestamp or recorded flat run."""
    path = Path(path)
    parts = path.parts
    for index in range(len(parts) - 1, -1, -1):
        if re.fullmatch(r"\d{8}T\d{6,12}Z", parts[index]) and "runs" in parts[:index]:
            return Path(*parts[:index + 1]), Path(*parts[index + 1:])
    for ancestor in (path, *path.parents):
        if ancestor.parent.name == 'runs' and (
            (ancestor / 'raw').is_dir() or ancestor.name in {'validation', 'diagnostics', 'precision-measurements'}
        ):
            return ancestor, path.relative_to(ancestor)
    return None


def run_directory(path):
    found = locate_run(path)
    return found[0] if found else Path(path)


def raw_directory(run):
    return run_directory(run) / "raw"


def analysis_directory(run):
    return run_directory(run) / "analysis"


def artifact_file(path):
    """Resolve a logical artifact to its declared raw or analysis location."""
    path = Path(path)
    found = locate_run(path)
    if not found:
        return path
    root, relative = found
    if relative == Path("."):
        return root
    parts = relative.parts
    explicit = parts[0] if parts and parts[0] in {"raw", "analysis"} else None
    if explicit:
        relative = Path(*parts[1:])
        if relative == Path("."):
            return root / explicit
    side = "analysis" if explicit == "analysis" or is_derived(relative) else "raw"
    return root / side / relative


def artifact_directory(path, pattern=None):
    path = Path(path)
    found = locate_run(path)
    if not found:
        return path
    root, relative = found
    if relative == Path("."):
        return root / ("analysis" if pattern and is_derived(pattern) else "raw")
    if relative.parts[0] in {"raw", "analysis"}:
        if relative.parts[0] == "raw" and pattern and is_derived(pattern):
            return root / "analysis" / Path(*relative.parts[1:])
        return artifact_file(path)
    return root / ("analysis" if is_derived(relative) or pattern and is_derived(pattern) else "raw") / relative


def read_text(path, *args, **kwargs):
    return artifact_file(path).read_text(*args, **kwargs)


def read_bytes(path, *args, **kwargs):
    return artifact_file(path).read_bytes(*args, **kwargs)


def output_file(path):
    path = artifact_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path, *args, **kwargs):
    result = output_file(path).write_text(*args, **kwargs)
    if locate_run(path):
        write_run_guides(run_directory(path))
    return result


def write_bytes(path, *args, **kwargs):
    return output_file(path).write_bytes(*args, **kwargs)


def open_file(path, mode="r", *args, **kwargs):
    target = output_file(path) if any(flag in mode for flag in "wax+") else artifact_file(path)
    return target.open(mode, *args, **kwargs)


def glob_files(path, pattern):
    return artifact_directory(path, pattern).glob(pattern)


def rglob_files(path, pattern):
    return artifact_directory(path, pattern).rglob(pattern)

def iter_files(path):
    return artifact_directory(path).iterdir()


def exists(path):
    return artifact_file(path).exists()


def stat(path):
    return artifact_file(path).stat()


def copy2(source, destination, *args, **kwargs):
    return shutil.copy2(artifact_file(source), output_file(destination), *args, **kwargs)


def copytree(source, destination, *args, **kwargs):
    source = artifact_directory(source)
    destination = artifact_directory(destination)
    return shutil.copytree(source, destination, *args, **kwargs)


def write_run_guides(run):
    """Refresh generated file indexes; preserve manually maintained experiment guides."""
    root = run_directory(run)
    marker = '<!-- generated-run-index -->'
    meanings = {
        'plan.json': '本次实际执行的阶段、重复次数、预算及启动配置。',
        'workloads.json': '本次冻结请求、prompt token、输出 token 和到达时刻。',
        'workload-manifest.json': '请求构造方法、随机状态、输入来源与 hash。',
        'source-hashes.json': '测量时依赖源码的仓库路径与 SHA256；源码本体留在实验及 common/。',
        'environment.json': '本次 GPU、端口、进程、输入 hash 和编译缓存信息。',
        'progress.json': '测量当场记录的已完成窗口指标，保留阶段、负载与重复编号。',
        'status.json': '运行完成状态与已完成测量数量。',
        'failure.json': '失败或中断原因；其余文件仅覆盖实际完成部分。',
        'aggregate.json': '按阶段和负载聚合的重复轮次均值与样本标准差。',
        'summary.csv': '逐轮性能指标表。',
        'aggregate.csv': '分组聚合指标的表格形式。',
        'audit.json': '固定工作量、抢占与采样到的同卡进程检查。',
        'input-sources.json': '分析产物对应的原始输入路径与 SHA256。',
        'source-checks.json': '带来源说明的源码核验结果。',
    }
    for side, description in (
        ('raw', '本次执行的配置、输入、测量记录、日志及环境。'),
        ('analysis', '从本次原始记录计算的检查、统计、比较及诊断图。'),
    ):
        folder = root / side
        guide = folder / 'README.md'
        if not folder.exists() or not any(folder.iterdir()):
            continue
        if guide.exists() and marker not in guide.read_text():
            continue
        files = sorted(p for p in folder.iterdir() if p.name != 'README.md' and not p.name.startswith('.'))
        lines = ['# ' + root.name + ' · ' + side, '', marker, '', description, '',
                 '执行顺序、负载和处理脚本见对应实验的 README。', '',
                 '| 文件或目录 | 内容 |', '|---|---|']
        for path in files:
            if path.is_dir():
                meaning = '该阶段或类别的记录；文件名前缀区分负载，rep 编号区分重复轮次。'
            else:
                meaning = meanings.get(path.name)
                if meaning is None:
                    meaning = {'.log': '服务或任务执行日志。', '.jsonl': '按行追加的步骤、请求或遥测事件。',
                               '.csv': '测量或统计的表格记录，表头给出字段。', '.png': '根据本次数据生成的诊断图。',
                               '.svg': '根据本次数据生成的矢量诊断图。', '.md': '本次分析结论与读取入口。'}.get(path.suffix)
                if meaning is None and path.suffix == '.json' and path.stat().st_size < 5000000:
                    try:
                        value = json.loads(path.read_text())
                        fields = list(value)[:8] if isinstance(value, dict) else []
                        meaning = '结构化记录，主要字段：' + '、'.join(fields) + '。' if fields else '逐项测量或分析记录列表。'
                    except (ValueError, OSError):
                        pass
                meaning = meaning or '本次' + ('采集记录' if side == 'raw' else '分析产物') + '，按文件名与对应测量阶段关联。'
            label = path.name + ('/' if path.is_dir() else '')
            lines.append('| [' + label + '](' + path.name + ') | ' + meaning + ' |')
        peer = root / ('analysis' if side == 'raw' else 'raw') / 'README.md'
        if peer.exists():
            lines += ['', '对应记录见 [另一阶段的数据说明](../' + peer.parent.name + '/README.md)。']
        guide.write_text('\n'.join(lines) + '\n')


def mkdir(path, *args, **kwargs):
    return artifact_directory(path).mkdir(*args, **kwargs)
