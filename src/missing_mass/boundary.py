"""A run that returned every entity found: the exact limit at that boundary.

When one run contains everything the runs found together, the data show no
entity that this run misses.  Every estimator with a term for that run then
puts its detection probability at 1, estimates ``N_hat = D`` and computes a
variance of zero (Chapman's variance has the factor ``n1 - m``, a log-linear
model sends the coefficient of the run to infinity), and the estimators with
a heterogeneity correction report an interval from a few singletons.  None
of these intervals reflects how little a handful of recaptured entities
says.

The check that replaces them needs one assumption: the containing run finds
every entity of the universe with the same probability, independently of the
other runs.  It asks how large the universe can be before that run would
contain every entity the other runs found with probability below ``alpha``
(:func:`missing_mass.core.containment_upper_limit`).  The other runs enter
only through the set of entities they found, so nothing is assumed about how
they depend on each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from missing_mass.core import Estimate, containment_upper_limit, normal_quantile
from missing_mass.history import CaptureHistory

__all__ = ["Containment", "containment", "widen_for_containment"]


@dataclass(frozen=True)
class Containment:
    """One or more runs returned every entity found.

    Attributes
    ----------
    runs:
        Positions (from 0) of the runs that contain every observed entity.
    n_observed:
        Number of distinct entities found.
    n_marked:
        Entities found by at least one run other than a containing run.
    alpha:
        One-sided error probability of the limit, ``(1 - level) / 2``.
    limit:
        The exact upper confidence limit for ``N`` (may be infinite).
    """

    runs: tuple[int, ...]
    n_observed: int
    n_marked: int
    alpha: float
    limit: float

    def message(self, who: str | None = None) -> str:
        """The note attached to an estimate; ``who`` names the containing sample."""
        if who is None:
            if len(self.runs) == 1:
                who = f"run {self.runs[0] + 1}"
            else:
                who = f"{len(self.runs)} runs each"
        if self.n_marked == 0:
            return (
                f"{who} returned every entity found and nothing else was found elsewhere: "
                "the number of entities cannot be bounded from above"
            )
        return (
            f"{who} returned every entity found: the upper limit is at least "
            f"{self.limit:.0f}, the largest universe from which a random draw of "
            f"{self.n_observed} entities still contains all {self.n_marked} that were found "
            f"elsewhere with probability {self.alpha:.3g} or more"
        )


def containment(history: CaptureHistory, level: float) -> Containment | None:
    """Describe the boundary case, or return ``None`` when no run contains everything.

    ``level`` is the two-sided confidence level of the interval the limit is
    meant for; the limit itself is one-sided at ``(1 - level) / 2``.
    """
    normal_quantile(level)  # rejects a level outside (0, 1) with the usual message
    d = history.n_observed
    if history.n_runs < 2 or d == 0:
        return None
    runs = tuple(int(t) for t in np.flatnonzero(history.run_sizes == d))
    if not runs:
        return None
    # A containing run holds every entity, so the entities found by exactly
    # one run are exactly those that no other run found.
    marked = d - int(history.incidence_freq[1])
    alpha = (1.0 - level) / 2.0
    return Containment(runs, d, marked, alpha, containment_upper_limit(d, marked, alpha))


def widen_for_containment(
    history: CaptureHistory, estimate: Estimate, who: str | None = None
) -> Estimate:
    """Raise the upper limit of ``estimate`` to the exact limit where it applies.

    The interval is only ever widened.  The limit is recorded under
    ``details["containment_limit"]`` and explained in a warning whether or
    not it changed the interval; when it is the reported upper limit the
    interval method reads ``"exact"``.
    """
    found = containment(history, estimate.level)
    if found is None:
        return estimate
    details = dict(estimate.details)
    details["containment_limit"] = found.limit
    exact = math.isfinite(found.limit) and found.limit >= estimate.ci_high
    return replace(
        estimate,
        ci_high=max(estimate.ci_high, found.limit),
        interval_method="exact" if exact else estimate.interval_method,
        warnings=(*estimate.warnings, found.message(who)),
        details=details,
    )
