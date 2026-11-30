"""Compatibility entry point; implementation: dr_tailsitter.visualization.landing_manuscript_figures."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dr_tailsitter.visualization import landing_manuscript_figures as _impl  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_impl.main())
else:
    sys.modules[__name__] = _impl
