"""Stable command-line entry point for the local calibration workbench."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "src"), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from calibration_workbench.server import main  # noqa: E402


if __name__ == "__main__":
    main()
