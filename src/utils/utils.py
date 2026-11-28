# ============================================================================
# 中文注释： 严格序列化、SHA-256 溯源与数值小工具。
# ============================================================================

"""Strict serialization, provenance, and small numerical helpers."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np


def json_safe(value: Any) -> Any:
    """Convert values to strict JSON without turning non-finite values valid."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def strict_json(value: Any) -> str:
    """Serialize a JSON-safe value and reject non-finite JSON constants."""

    return json.dumps(
        json_safe(value), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    """Return the SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(strict_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trapz(values: np.ndarray, times: np.ndarray) -> float:
    """Trapz."""
    if values.size < 2:
        return 0.0
    try:
        return float(np.trapezoid(values, times))
    except AttributeError:
        return float(np.trapz(values, times))


def dependency_manifest() -> dict[str, Any]:
    """Return versions without making availability look like a valid result."""

    result: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for module_name in ("numpy", "scipy", "casadi", "matplotlib"):
        try:
            module = __import__(module_name)
            result[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as error:  # pragma: no cover - environment dependent
            result[module_name] = {"status": "unavailable", "error": type(error).__name__}
    return result


def read_json(path: Path) -> dict[str, Any]:
    """Read json."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite JSON token {value}")))


def git_revision(root: Path) -> str | None:
    """Return a revision when this package is inside a git worktree."""

    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False, capture_output=True, text=True, timeout=5,
        )
        text = completed.stdout.strip()
        return text or None
    except Exception:
        return None


