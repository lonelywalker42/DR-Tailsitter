"""Shared helpers for the study modules: JSON I/O, run records, results layout, parallel workers.

``clean`` and ``identity`` reproduce the E1-E7 definitions exactly, so case
identifiers computed here match the saved E1-E7 case_id values.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SINGLE_THREAD_ENV = {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                      'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}


def ensure_import_paths() -> None:
    """Put the project root and src/ on sys.path (single place for this)."""
    for path in (ROOT/'src', ROOT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def clean(value: Any) -> Any:
    """JSON-safe copy: arrays to lists, non-finite floats to None."""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def identity(value: Any) -> str:
    """24-hex content identifier, identical to the E1-E7 case_id rule."""
    text = json.dumps(clean(value), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _retry(action, attempts: int = 30):
    # Windows can briefly deny access while another process replaces a file.
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts-1:
                raise
            time.sleep(.01*(1+min(attempt, 9)))


def read_json(path: str | Path) -> Any:
    return _retry(lambda: json.loads(Path(path).read_text(encoding='utf-8')))


def save_json(path: str | Path, value: Any, indent: int = 1) -> Path:
    """Atomic UTF-8 JSON write; NaN/inf are stored as null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=indent, allow_nan=False), encoding='utf-8')
    _retry(lambda: tmp.replace(path))
    return path


def git_state(root: Path = ROOT) -> dict[str, Any]:
    def git(*args):
        try:
            return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git('status', '--porcelain')
    return dict(commit=git('rev-parse', 'HEAD'), branch=git('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty=None if status is None else bool(status))


def machine_record(workers: int | None = None) -> dict[str, Any]:
    """Facts that wall-clock search budgets depend on."""
    return dict(platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
                python=sys.version.split()[0], parallel_workers=workers)


def source_hashes(paths: Iterable[str | Path]) -> dict[str, str]:
    return {str(Path(p).resolve().relative_to(ROOT)).replace('\\', '/'): sha256_file(p) for p in paths}


def start_run_record(out: Path, *, study: str, action: str, argv: Sequence[str], sources: Iterable[str | Path],
                     config: Any = None, workers: int | None = None) -> dict[str, Any]:
    record = dict(study=study, action=action, argv=list(argv), started_epoch=time.time(), finished_epoch=None,
                  git=git_state(), machine=machine_record(workers), source_hashes=source_hashes(sources),
                  config_identity=None if config is None else identity(config))
    save_json(Path(out)/'run_record.json', record)
    return record


def finish_run_record(out: Path, record: dict[str, Any], **extra: Any) -> None:
    record.update(finished_epoch=time.time(), wall_s=time.time()-record['started_epoch'], **extra)
    save_json(Path(out)/'run_record.json', record)


def require_new_or_resumable(out: Path, resume: bool) -> Path:
    """Refuse to write into a finished run unless explicitly resuming."""
    out = Path(out)
    record = out/'run_record.json'
    if out.exists() and any(out.iterdir()) and not resume:
        raise SystemExit(f'{out} is not empty; pass --resume to continue an unfinished run')
    if resume and record.exists() and read_json(record).get('finished_epoch'):
        raise SystemExit(f'{out} holds a finished run; choose a new --output-dir')
    out.mkdir(parents=True, exist_ok=True)
    return out


def study_run(topic: str, config_path: str | Path) -> tuple[dict[str, Any], str, Path]:
    """(run config, run_id, results directory) for one experiment config of a study.

    run_id is the config file stem. Results go to results/<topic>/<run_id>/ unless the config names a
    "results_dir" (used by configs that describe runs completed before this layout existed).
    """
    spec = read_json(config_path)
    run_id = Path(config_path).stem
    out = ROOT/spec['results_dir'] if 'results_dir' in spec else ROOT/'results'/topic/run_id
    return spec, run_id, out.resolve()


def axis_values(spec) -> list[float]:
    """Explicit list, or {"start", "stop", "step"} with stop included when it lies on the grid."""
    if isinstance(spec, dict):
        return [float(v) for v in np.arange(spec['start'], spec['stop']+1e-9*spec['step'], spec['step'])]
    return [float(v) for v in spec]


def spawn_workers(jobs: Sequence[tuple[str, Sequence[str]]], workers: int, log_dir: Path,
                  cwd: Path = ROOT) -> dict[str, int]:
    """Run (name, argv) jobs with at most ``workers`` single-threaded children."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **SINGLE_THREAD_ENV)
    pending, running, codes = list(jobs), [], {}
    while pending or running:
        while pending and len(running) < workers:
            name, argv = pending.pop(0)
            log = (log_dir/f'{name}.log').open('a', encoding='utf-8')
            running.append((name, subprocess.Popen(list(argv), cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        time.sleep(1)
        for item in list(running):
            name, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                codes[name] = proc.returncode
                print(f'done {name} exit={proc.returncode}', flush=True)
    return codes
