# ============================================================================
# 中文注释： experiments 包：论文研究运行层（cli/config/suite/research/dispatch/tasks）。
# ============================================================================

"""Paper-facing experiment runners for the semantic methodology objects.

The package is intentionally thin: experiment definitions live in
``protocol.py`` and the command-line entry point is ``run_experiments.py``.
The numerical model remains in ``src/``; this package only chooses samples,
records evidence, and exports auditable arrays.
"""

