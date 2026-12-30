"""``python -m missing_mass`` runs the ``missing-mass`` command."""

from __future__ import annotations

import sys

from missing_mass.cli import main

if __name__ == "__main__":
    sys.exit(main())
