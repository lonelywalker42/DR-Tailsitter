"""Compatibility alias for dr_tailsitter.utils.atomic_output."""
import sys as _sys
from importlib import import_module as _import_module
_sys.modules[__name__] = _import_module("dr_tailsitter.utils.atomic_output")
