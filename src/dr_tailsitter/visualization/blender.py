"""Shared Blender executable discovery; renderer runs in Blender's Python."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

def find_blender(explicit):
    """Locate a Blender executable."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("BLENDER_EXE"):
        candidates.append(Path(os.environ["BLENDER_EXE"]))
    for base in (Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files")):
        if base.exists():
            candidates.extend(sorted(base.glob("Blender*/blender.exe")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which("blender")
    if found:
        return Path(found)
    raise FileNotFoundError("Blender executable not found; pass --blender or set BLENDER_EXE")
