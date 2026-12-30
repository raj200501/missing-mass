"""missing-mass: recall without a gold set.

Estimate how many entities a retrieval system has not found yet from the
overlap structure of repeated runs, with confidence intervals, yield forecasts
and stopping rules.

The three entry points are :func:`estimate`, :func:`forecast` and
:func:`should_stop`; :func:`diagnose` reports which assumptions hold.
"""

from missing_mass.api import estimate, estimate_all, forecast, should_stop
from missing_mass.core import Estimate, InsufficientDataError, MissingMassError
from missing_mass.diagnostics import Diagnostics, diagnose
from missing_mass.forecasting import YieldForecast
from missing_mass.history import CaptureHistory
from missing_mass.records import Record, Run
from missing_mass.stopping import StopDecision

__version__ = "0.1.0"

__all__ = [
    "CaptureHistory",
    "Diagnostics",
    "Estimate",
    "InsufficientDataError",
    "MissingMassError",
    "Record",
    "Run",
    "StopDecision",
    "YieldForecast",
    "__version__",
    "diagnose",
    "estimate",
    "estimate_all",
    "forecast",
    "should_stop",
]
