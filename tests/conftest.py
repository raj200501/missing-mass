"""Configuration shared by the tests."""

from __future__ import annotations

import os

from hypothesis import settings

# An ordinary run draws the same cases every time (for a given Python and
# hypothesis version), so a first run on another machine cannot fail on a case
# that the checks of this repository never saw.  New cases are explored on
# purpose: tools/property_sweep.sh runs the property tests under the "sweep"
# profile, once per seed.
settings.register_profile("fixed", derandomize=True, database=None)
settings.register_profile("sweep", derandomize=False, database=None, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "fixed"))
