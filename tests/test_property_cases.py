"""An ordinary run of the property tests draws the same cases every time."""

from __future__ import annotations

import os

from hypothesis import given, settings
from hypothesis import strategies as st

SWEEP = os.environ.get("HYPOTHESIS_PROFILE") == "sweep"
SEEN: list[list[int]] = []


def _draw() -> list[int]:
    drawn: list[int] = []

    @settings(max_examples=20, deadline=None)
    @given(st.integers(min_value=0, max_value=10**9))
    def collect(value: int) -> None:
        drawn.append(value)

    collect()
    return drawn


def test_cases_are_fixed_unless_a_sweep_is_asked_for() -> None:
    # Settings made in a test module inherit from the profile of conftest.py.
    assert settings().derandomize is not SWEEP
    assert settings().database is None
    first, second = _draw(), _draw()
    assert len(first) == 20
    if not SWEEP:
        assert first == second
