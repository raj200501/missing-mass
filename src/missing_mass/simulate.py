"""Closed-world simulator with a known number of entities.

The estimators in this package are judged against a population whose size is
known.  This module draws such populations: ``N`` entities with unequal
discoverability, ``k`` runs with a prescribed mean detection probability,
optional positive dependence between runs, optional repeats inside a run, and
optional noisy surface forms (names, URLs) for entity-resolution experiments.

Model
-----
Entity ``i`` has a latent discoverability ``w_i > 0`` with ``mean(w) = 1``.
Run ``t`` has an effort ``e_t > 0`` and detects entity ``i`` with marginal
probability

``p_it = 1 - exp(-e_t * w_i)``

(the probability of at least one event of a Poisson process with rate
``e_t * w_i``).  The efforts are solved so that ``mean_i(p_it)`` equals the
requested mean detection probability of run ``t``.

Dependence between runs is introduced by a Gaussian copula.  With
``b_{i,g}`` and ``eps_it`` independent standard normals and ``g(t)`` the group
of run ``t``,

``z_it = sqrt(rho) * b_{i,g(t)} + sqrt(1 - rho) * eps_it``

and entity ``i`` is detected by run ``t`` iff ``Phi(z_it) < p_it``.  Because
``z_it`` is standard normal, ``Phi(z_it)`` is uniform and the marginal
probability is exactly ``p_it`` for every ``rho``.  Runs of the same group have
latent correlation ``rho`` given ``w_i`` (positive dependence); runs of
different groups are conditionally independent given ``w_i``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy import special

from missing_mass.core import FloatArray, IntArray, MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.records import Record, Run

__all__ = [
    "HETEROGENEITY_KINDS",
    "LEGAL_SUFFIXES",
    "MAX_CELLS",
    "SimulationError",
    "World",
    "WorldConfig",
    "entity_names",
    "perturb_name",
    "simulate_world",
    "solve_efforts",
]

BoolArray = NDArray[np.bool_]

#: Accepted values of :attr:`WorldConfig.heterogeneity`.
HETEROGENEITY_KINDS: tuple[str, ...] = ("none", "lognormal", "zipf")

#: Legal-form suffixes that name perturbation may add or drop.
LEGAL_SUFFIXES: tuple[str, ...] = ("Inc", "LLC", "Ltd", "GmbH")

_PREFIX_WORDS: tuple[str, ...] = (
    "Northwind", "Bluebird", "Redwood", "Lakeside", "Summit", "Harbor",
    "Cedar", "Maple", "Granite", "Copper", "Silverline", "Brightwater",
    "Stonebridge", "Oakfield", "Riverbend", "Clearview", "Highland", "Meadow",
    "Pinecrest", "Ironwood", "Sunridge", "Westgate", "Eastbrook", "Kingsley",
    "Fairmont", "Greenfield", "Ashford", "Birchwood", "Crestline", "Driftwood",
    "Elmhurst", "Fairhaven", "Glenview", "Hawthorne", "Juniper", "Keystone",
    "Larkspur", "Millbrook", "Newhaven", "Orchard", "Parkside", "Quarry",
    "Ridgeway", "Seaborn", "Thornbury", "Upland", "Valemont", "Windmere",
    "Yellowpine", "Zephyr", "Amberley", "Bayview", "Coldstream", "Dunmore",
    "Everton", "Falcon", "Garnet", "Hollis", "Islington", "Jasper",
)  # fmt: skip

_SECTOR_WORDS: tuple[str, ...] = (
    "Analytics", "Logistics", "Software", "Systems", "Consulting", "Partners",
    "Holdings", "Foods", "Bakery", "Books", "Media", "Studios",
    "Networks", "Robotics", "Energy", "Motors", "Textiles", "Furniture",
    "Ceramics", "Outfitters", "Roasters", "Brewing", "Publishing", "Freight",
    "Aviation", "Capital", "Ventures", "Design", "Architects", "Engineering",
    "Instruments", "Optics", "Printing", "Travel", "Hospitality", "Kitchens",
    "Gardens", "Supply", "Works", "Mills", "Trading", "Shipping",
    "Records", "Games", "Cycles", "Tools", "Solar", "Audio",
    "Interiors", "Surveying",
)  # fmt: skip

_MIDDLE_WORDS: tuple[str, ...] = (
    "Pacific", "Atlantic", "Northern", "Southern", "Eastern", "Western",
    "Central", "Coastal", "Alpine", "Urban", "Global", "Regional",
    "Metro", "Valley", "Prairie", "Island", "Canyon", "Lakeshore",
    "Midland", "National",
)  # fmt: skip

_CITIES: tuple[str, ...] = (
    "Tokyo", "Delhi", "Shanghai", "Sao Paulo", "Mexico City", "Cairo",
    "Mumbai", "Beijing", "Dhaka", "Osaka", "New York", "Karachi",
    "Buenos Aires", "Istanbul", "Lagos", "Manila", "Rio de Janeiro", "Los Angeles",
    "Paris", "London", "Jakarta", "Lima", "Bangkok", "Seoul",
    "Nagoya", "Chicago", "Toronto", "Madrid", "Sydney", "Berlin",
    "Nairobi", "Singapore",
)  # fmt: skip

_TWO_WORD_NAMES = len(_PREFIX_WORDS) * len(_SECTOR_WORDS)
_THREE_WORD_NAMES = _TWO_WORD_NAMES * len(_MIDDLE_WORDS)
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")
_MAX_BISECTIONS = 80
_COARSE_BISECTIONS = 12
_NEWTON_STEPS = 8
_EFFORT_TOLERANCE = 1e-12

#: Largest ``max(n_entities, 1) * max(n_runs, 1)`` that :func:`simulate_world` accepts.
MAX_CELLS = 10**9


class SimulationError(MissingMassError, ValueError):
    """The requested world cannot be simulated (for example an unreachable target)."""


# --------------------------------------------------------------------- validation


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_label(value: object) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"groups must hold integer labels, got {value!r}")
    return int(value)


def _check_count(name: str, value: object) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {number}")
    return number


def _check_real(name: str, value: object, low: float, high: float, *, open_ends: bool) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
        value, (bool, np.bool_)
    ):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    inside = low < number < high if open_ends else low <= number <= high
    if not inside:
        bounds = f"({low:g}, {high:g})" if open_ends else f"[{low:g}, {high:g}]"
        raise ValueError(f"{name} must be in {bounds}, got {value!r}")
    return number


@dataclass(frozen=True)
class WorldConfig:
    """Parameters of a simulated closed world.

    Parameters
    ----------
    n_entities:
        True number of entities ``N`` (0 gives an empty world).
    n_runs:
        Number of runs ``k`` (0 gives a world in which nothing is found).
    heterogeneity:
        Distribution of the discoverability ``w_i``, always scaled to mean 1:
        ``"none"`` (``w_i = 1``), ``"lognormal"``
        (``w_i = exp(sigma * z_i - sigma**2 / 2)`` with ``z_i`` standard
        normal) or ``"zipf"`` (``w_i`` proportional to ``rank_i**(-zipf_exponent)``
        for a random assignment of the ranks ``1..N``).
    sigma:
        Log-scale standard deviation of the lognormal weights.  The population
        coefficient of variation of ``w`` is ``sqrt(exp(sigma**2) - 1)``.
    zipf_exponent:
        Exponent of the rank-size law (0 gives equal weights).
    mean_detection:
        Target mean detection probability of each run, strictly between 0 and
        1: one number for all runs or one number per run.
    rho:
        Latent Gaussian-copula correlation between runs of the same group, in
        ``[0, 1]``.  ``rho = 0`` gives runs that are independent given ``w``.
    groups:
        Group label of each run.  ``None`` pairs up consecutive runs:
        ``(0, 0, 1, 1, 2, 2, ...)``.
    duplicate_rate:
        Probability that a detected entity is returned twice by the run that
        detected it (count 2 instead of 1).
    name_noise:
        Probability that an emitted record carries a perturbed name.
    url_rate:
        Probability that an emitted record carries a URL.
    cost_per_run:
        Cost attached to every run.

    Raises
    ------
    ValueError
        If any parameter is outside its documented range.
    """

    n_entities: int = 1000
    n_runs: int = 4
    heterogeneity: str = "lognormal"
    sigma: float = 1.0
    zipf_exponent: float = 1.0
    mean_detection: float | tuple[float, ...] = 0.2
    rho: float = 0.0
    groups: tuple[int, ...] | None = None
    duplicate_rate: float = 0.0
    name_noise: float = 0.0
    url_rate: float = 0.7
    cost_per_run: float = 1.0

    def __post_init__(self) -> None:
        n_entities = _check_count("n_entities", self.n_entities)
        n_runs = _check_count("n_runs", self.n_runs)
        if self.heterogeneity not in HETEROGENEITY_KINDS:
            raise ValueError(
                f"heterogeneity must be one of {HETEROGENEITY_KINDS}, got {self.heterogeneity!r}"
            )
        sigma = _check_real("sigma", self.sigma, 0.0, math.inf, open_ends=False)
        exponent = _check_real("zipf_exponent", self.zipf_exponent, 0.0, math.inf, open_ends=False)
        if not math.isfinite(sigma) or not math.isfinite(exponent):
            raise ValueError("sigma and zipf_exponent must be finite")

        mean_detection: float | tuple[float, ...]
        raw_detection: object = self.mean_detection
        if isinstance(raw_detection, (tuple, list)):
            if len(raw_detection) != n_runs:
                raise ValueError(
                    f"mean_detection has {len(raw_detection)} values for {n_runs} runs"
                )
            mean_detection = tuple(
                _check_real(f"mean_detection[{t}]", value, 0.0, 1.0, open_ends=True)
                for t, value in enumerate(raw_detection)
            )
        else:
            mean_detection = _check_real("mean_detection", raw_detection, 0.0, 1.0, open_ends=True)

        rho = _check_real("rho", self.rho, 0.0, 1.0, open_ends=False)
        groups: tuple[int, ...] | None = None
        raw_groups: object = self.groups
        if raw_groups is not None:
            if not isinstance(raw_groups, (tuple, list)):
                raise ValueError("groups must be a tuple with one integer label per run")
            if len(raw_groups) != n_runs:
                raise ValueError(f"groups has {len(raw_groups)} labels for {n_runs} runs")
            groups = tuple(_check_label(label) for label in raw_groups)
        duplicate_rate = _check_real(
            "duplicate_rate", self.duplicate_rate, 0.0, 1.0, open_ends=False
        )
        name_noise = _check_real("name_noise", self.name_noise, 0.0, 1.0, open_ends=False)
        url_rate = _check_real("url_rate", self.url_rate, 0.0, 1.0, open_ends=False)
        cost = _check_real("cost_per_run", self.cost_per_run, 0.0, math.inf, open_ends=False)
        if not math.isfinite(cost):
            raise ValueError("cost_per_run must be finite")

        for name, value in (
            ("n_entities", n_entities),
            ("n_runs", n_runs),
            ("sigma", sigma),
            ("zipf_exponent", exponent),
            ("mean_detection", mean_detection),
            ("rho", rho),
            ("groups", groups),
            ("duplicate_rate", duplicate_rate),
            ("name_noise", name_noise),
            ("url_rate", url_rate),
            ("cost_per_run", cost),
        ):
            object.__setattr__(self, name, value)

    @property
    def detection_targets(self) -> tuple[float, ...]:
        """Target mean detection probability of each run (length ``n_runs``)."""
        if isinstance(self.mean_detection, tuple):
            return self.mean_detection
        return (float(self.mean_detection),) * self.n_runs

    @property
    def run_groups(self) -> tuple[int, ...]:
        """Group label of each run; the default pairs up consecutive runs."""
        if self.groups is not None:
            return self.groups
        return tuple(t // 2 for t in range(self.n_runs))

    @property
    def run_ids(self) -> tuple[str, ...]:
        """Run labels ``run1 .. runk`` in execution order."""
        return tuple(f"run{t + 1}" for t in range(self.n_runs))


# ----------------------------------------------------------------------- efforts


def _mean_detection(weights: FloatArray, efforts: FloatArray) -> FloatArray:
    """``mean_i(1 - exp(-e * w_i))`` for every effort ``e`` in ``efforts``.

    The work array has one row per effort so that the mean runs along the
    contiguous axis, where numpy sums pairwise; the rounding error then grows
    with ``log(N)`` instead of ``N``.
    """
    with np.errstate(over="ignore"):
        # An overflowing product e * w_i is -inf and gives the correct limit p = 1.
        out: FloatArray = np.multiply.outer(-efforts, weights)
    np.expm1(out, out=out)
    result: FloatArray = -out.mean(axis=1)
    return result


def solve_efforts(weights: FloatArray, targets: Sequence[float] | FloatArray) -> FloatArray:
    """Solve the run efforts that give the requested mean detection probabilities.

    For each target ``m`` the function returns the root ``e`` of

    ``g(e) = mean_i(1 - exp(-e * w_i)) = m``.

    ``g`` is continuous and strictly increasing from 0 to the share of
    positive weights, so the root is unique.  By Jensen's inequality
    ``g(e) <= 1 - exp(-e * mean(w))``, hence ``e >= -log(1 - m) / mean(w)``,
    which is used as the lower end of the bracket (and is the exact root for
    equal weights).  The upper end is found by doubling and the bracket is
    narrowed by bisection, for all distinct targets at once.  The root is then
    refined by a few Newton steps confined to the bracket; if the achieved
    mean is not within a relative ``1e-12`` of the target, bisection is run
    to convergence instead, so the result never depends on Newton's method
    behaving well.

    Parameters
    ----------
    weights:
        Non-negative, finite discoverabilities ``w_i`` with a positive, finite
        mean.
    targets:
        Target mean detection probabilities, each strictly between 0 and 1.

    Returns
    -------
    FloatArray
        One effort per target.

    Raises
    ------
    SimulationError
        If the weights are invalid, if a target cannot be reached (for example
        when weights have underflowed to zero for too many entities), or if
        the root is too small or too large to be represented as a positive,
        finite double.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    m = np.asarray(targets, dtype=np.float64).ravel()
    if m.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not bool(np.all((m > 0.0) & (m < 1.0))):
        raise SimulationError("mean detection targets must be strictly between 0 and 1")
    if w.size == 0:
        raise SimulationError("cannot solve efforts for an empty set of weights")
    if not bool(np.all(np.isfinite(w))) or bool(np.any(w < 0.0)):
        raise SimulationError("discoverability weights must be finite and non-negative")
    with np.errstate(over="ignore"):
        mean_weight = float(w.mean())
    if not (mean_weight > 0.0 and math.isfinite(mean_weight)):
        raise SimulationError("discoverability weights must have a positive, finite mean")
    reachable = float(np.count_nonzero(w)) / w.size
    if bool(np.any(m >= reachable)):
        raise SimulationError(
            f"mean detection {float(np.max(m)):g} is unreachable: only a share {reachable:g} of "
            "the entities has a positive discoverability; reduce sigma or zipf_exponent"
        )

    unique, inverse = np.unique(m, return_inverse=True)
    with np.errstate(over="ignore", under="ignore"):
        low: FloatArray = -np.log1p(-unique) / mean_weight
    if not bool(np.all(np.isfinite(low) & (low > 0.0))):
        # A bracket that starts at 0 or inf can never be doubled to a finite root.
        raise SimulationError(
            "the effort for the requested mean detection is not representable in double "
            "precision; rescale the weights to mean 1 or move mean_detection away from 0"
        )
    high = low.copy()
    while True:
        short = _mean_detection(w, high) < unique
        if not bool(short.any()):
            break
        low = np.where(short, high, low)
        with np.errstate(over="ignore"):
            high = np.where(short, 2.0 * high, high)
        if not bool(np.all(np.isfinite(high))):
            raise SimulationError(
                "the requested mean detection cannot be reached with a finite effort; "
                "reduce mean_detection, sigma or zipf_exponent"
            )
    low, high = _bisect(w, unique, low, high, _COARSE_BISECTIONS)
    root = _newton_polish(w, unique, low, high)
    residual = np.abs(_mean_detection(w, root) - unique)
    rough = ~(residual <= _EFFORT_TOLERANCE * unique)
    if bool(rough.any()):
        low, high = _bisect(w, unique, low, high, _MAX_BISECTIONS)
        root = np.where(rough, low + 0.5 * (high - low), root)
    if not bool(np.all(np.isfinite(root) & (root > 0.0))):
        raise SimulationError("the solved efforts are not positive and finite")
    efforts: FloatArray = root[inverse.ravel()]
    return efforts


def _bisect(
    weights: FloatArray, targets: FloatArray, low: FloatArray, high: FloatArray, steps: int
) -> tuple[FloatArray, FloatArray]:
    """Halve every bracket ``[low, high]`` up to ``steps`` times."""
    for _ in range(steps):
        # low + (high - low) / 2 cannot overflow, unlike (low + high) / 2.
        mid = low + 0.5 * (high - low)
        if bool(np.all((mid <= low) | (mid >= high))):
            break
        short = _mean_detection(weights, mid) < targets
        low = np.where(short, mid, low)
        high = np.where(short, high, mid)
    return low, high


def _newton_polish(
    weights: FloatArray, targets: FloatArray, low: FloatArray, high: FloatArray
) -> FloatArray:
    """Refine the lower bracket ends by Newton steps kept inside the brackets.

    ``g(e) = mean_i(1 - exp(-e * w_i))`` is increasing and concave with
    ``g'(e) = mean_i(w_i * exp(-e * w_i))``, so Newton's iteration started at
    a point left of the root increases monotonically towards it.
    """
    effort = low.copy()
    mean_weight = float(weights.mean())
    for _ in range(_NEWTON_STEPS):
        # minus_p[j, i] = exp(-e_j * w_i) - 1 = -p_ij, so that
        # g = -mean(minus_p) and g' = mean(w) + mean(w * minus_p).
        with np.errstate(over="ignore"):
            minus_p: FloatArray = np.multiply.outer(-effort, weights)
        np.expm1(minus_p, out=minus_p)
        gap = targets + minus_p.mean(axis=1)
        slope = mean_weight + (minus_p @ weights) / weights.size
        with np.errstate(divide="ignore", invalid="ignore"):
            proposal = effort + gap / slope
        update = np.where(np.isfinite(proposal), np.clip(proposal, low, high), effort)
        settled = bool(np.all(np.abs(update - effort) <= 4e-16 * effort))
        effort = update
        if settled:
            break
    return effort


# ------------------------------------------------------------------------- names


def _check_seed(seed: object) -> int:
    try:
        return _check_count("seed", seed)
    except ValueError:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}") from None


def _name_codes(n: int, seed: int) -> tuple[list[int], list[int]]:
    """Permuted name codes of the first ``n`` entities.

    Returns the two-word codes (entities ``0 .. _TWO_WORD_NAMES - 1``) and the
    three-word codes (all later entities, reused cyclically with a numeric
    suffix once the three-word names are exhausted).  The permutations depend
    on the seed only, so the first ``m`` names do not change with ``n``.
    """
    rng = np.random.default_rng([seed, 0x6E616D65])
    two = rng.permutation(_TWO_WORD_NAMES)
    three = rng.permutation(_THREE_WORD_NAMES) if n > _TWO_WORD_NAMES else two[:0]
    return two.tolist(), three.tolist()


def entity_names(n: int, seed: int = 0) -> list[str]:
    """Return ``n`` distinct company-like names, deterministically.

    Names are built from fixed word lists: ``"<prefix> <sector>"`` (for example
    ``"Northwind Analytics"``) for the first 3,000 entities, then
    ``"<prefix> <middle> <sector>"`` for the next 60,000, then the three-word
    names again with a numeric suffix (``"... 2"``, ``"... 3"``, ...).  The
    order in which the combinations are used is a permutation fixed by
    ``seed``.  Names are unique even when compared case-insensitively, and
    ``entity_names(m, seed) == entity_names(n, seed)[:m]`` for ``m <= n``.

    Parameters
    ----------
    n:
        Number of names (non-negative).
    seed:
        Non-negative integer selecting the permutation.

    Raises
    ------
    ValueError
        If ``n`` or ``seed`` is not a non-negative integer.
    """
    count = _check_count("n", n)
    two, three = _name_codes(count, _check_seed(seed))
    n_prefix = len(_PREFIX_WORDS)
    names: list[str] = []
    for code in two[:count]:
        names.append(f"{_PREFIX_WORDS[code % n_prefix]} {_SECTOR_WORDS[code // n_prefix]}")
    for j in range(count - len(names)):
        cycle, position = divmod(j, _THREE_WORD_NAMES)
        code = three[position]
        pair, middle = code % _TWO_WORD_NAMES, code // _TWO_WORD_NAMES
        name = (
            f"{_PREFIX_WORDS[pair % n_prefix]} {_MIDDLE_WORDS[middle]} "
            f"{_SECTOR_WORDS[pair // n_prefix]}"
        )
        names.append(name if cycle == 0 else f"{name} {cycle + 1}")
    return names


def _entity_cities(n: int, seed: int) -> list[str]:
    """City of each entity: a deterministic, roughly uniform draw from the city list."""
    rng = np.random.default_rng([seed, 0x63697479])
    table = rng.integers(0, len(_CITIES), size=4096).tolist()
    return [_CITIES[table[(i * 2654435761 + i // 4096) % 4096]] for i in range(n)]


def _slug(name: str) -> str:
    return _SLUG_PATTERN.sub("-", name.lower()).strip("-")


def _pick(rng: np.random.Generator, n: int) -> int:
    return int(rng.integers(0, n))


def perturb_name(name: str, rng: np.random.Generator) -> str:
    """Return a surface variant of ``name`` that differs from it.

    One of six edits is applied, chosen uniformly: add or drop a legal suffix
    (one of :data:`LEGAL_SUFFIXES`; dropped when the name already ends with
    one), change the case, replace one character, delete one character, insert
    one character, or add punctuation.  The result is never empty and never
    equal to the input.

    Parameters
    ----------
    name:
        The clean name.
    rng:
        Source of randomness.
    """
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    edit = _pick(rng, 6)
    out = name
    if edit == 0:
        words = name.rstrip(".").split()
        known = {suffix.lower() for suffix in LEGAL_SUFFIXES}
        if len(words) > 1 and words[-1].lower() in known:
            out = " ".join(words[:-1]).rstrip(",")
        else:
            suffix = LEGAL_SUFFIXES[_pick(rng, len(LEGAL_SUFFIXES))]
            out = f"{name}{(' ', ', ')[_pick(rng, 2)]}{suffix}{('', '.')[_pick(rng, 2)]}"
    elif edit == 1:
        options = [v for v in (name.upper(), name.lower(), name.swapcase()) if v != name]
        if options:
            out = options[_pick(rng, len(options))]
    elif edit == 2 and name:
        at = _pick(rng, len(name))
        choices = [c for c in _LETTERS if c != name[at].lower()]
        out = name[:at] + choices[_pick(rng, len(choices))] + name[at + 1 :]
    elif edit == 3 and len(name) > 1:
        at = _pick(rng, len(name))
        out = name[:at] + name[at + 1 :]
    elif edit == 4:
        at = _pick(rng, len(name) + 1)
        out = name[:at] + _LETTERS[_pick(rng, len(_LETTERS))] + name[at:]
    else:
        style = _pick(rng, 3)
        if style == 0 and " " in name:
            out = name.replace(" ", "-", 1)
        elif style == 1 and " " in name:
            out = name.replace(" ", ", ", 1)
        else:
            out = name + "."
    if out == name or not out.strip():
        out = name + "."
    return out


# ------------------------------------------------------------------------- world


@dataclass(frozen=True, eq=False)
class World:
    """One simulated world: the truth and what every run detected.

    Parameters
    ----------
    config:
        The configuration the world was drawn from.
    discoverability:
        ``w_i``, shape ``(N,)``, mean 1.
    detection_prob:
        ``p_it = 1 - exp(-e_t * w_i)``, shape ``(N, k)``.
    detected:
        Boolean array of shape ``(N, k)``; row ``i`` is all ``False`` for an
        entity that no run found.
    counts:
        Integer array of shape ``(N, k)``: how many times run ``t`` returned
        entity ``i`` (0, 1 or 2).
    name_seed:
        Seed of the canonical names (see :func:`entity_names`).
    """

    config: WorldConfig
    discoverability: FloatArray
    detection_prob: FloatArray
    detected: BoolArray
    counts: IntArray
    name_seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.config, WorldConfig):
            raise TypeError("config must be a WorldConfig")
        n, k = self.config.n_entities, self.config.n_runs
        # Views, so that marking the stored arrays read-only below does not
        # change the flags of the arrays the caller passed in.
        weights = np.ascontiguousarray(self.discoverability, dtype=np.float64).view()
        prob = np.ascontiguousarray(self.detection_prob, dtype=np.float64).view()
        detected = np.ascontiguousarray(self.detected, dtype=np.bool_).view()
        counts = np.ascontiguousarray(self.counts, dtype=np.int64).view()
        if weights.shape != (n,):
            raise ValueError(f"discoverability must have shape ({n},)")
        for name, array in (("detection_prob", prob), ("detected", detected), ("counts", counts)):
            if array.shape != (n, k):
                raise ValueError(f"{name} must have shape ({n}, {k})")
        if not bool(np.all(np.isfinite(weights) & (weights >= 0.0))):
            raise ValueError("discoverability must be finite and non-negative")
        if not bool(np.all((prob >= 0.0) & (prob <= 1.0))):
            raise ValueError("detection_prob must lie in [0, 1]")
        if not bool(np.array_equal(counts > 0, detected)) or bool(np.any(counts < 0)):
            raise ValueError("counts must be positive where detected is True and 0 elsewhere")
        _check_seed(self.name_seed)
        for name, array in (
            ("discoverability", weights),
            ("detection_prob", prob),
            ("detected", detected),
            ("counts", counts),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    # ------------------------------------------------------------------- truth

    @property
    def n_entities(self) -> int:
        """True number of entities ``N``."""
        return self.config.n_entities

    @property
    def n_runs(self) -> int:
        """Number of runs ``k``."""
        return self.config.n_runs

    @cached_property
    def n_found(self) -> int:
        """Number of entities detected by at least one run (``D``)."""
        return int(np.count_nonzero(self.detected.any(axis=1))) if self.n_runs else 0

    @property
    def true_recall(self) -> float:
        """``D / N``; ``nan`` for an empty world."""
        return self.n_found / self.n_entities if self.n_entities else math.nan

    def recall_after(self, t: int) -> float:
        """True recall of the first ``t`` runs, ``t = 0 .. k``.

        This is the number of entities detected by at least one of the runs
        ``1 .. t`` divided by ``N`` (``nan`` for an empty world).
        """
        if not _is_int(t) or not 0 <= int(t) <= self.n_runs:
            raise ValueError(f"t must be an integer between 0 and {self.n_runs}, got {t!r}")
        if self.n_entities == 0:
            return math.nan
        found = int(np.count_nonzero(self.detected[:, : int(t)].any(axis=1))) if t else 0
        return found / self.n_entities

    @cached_property
    def entity_ids(self) -> tuple[str, ...]:
        """True identifier of every entity: ``e000000``, ``e000001``, ..."""
        return tuple(f"e{i:06d}" for i in range(self.n_entities))

    @property
    def run_ids(self) -> tuple[str, ...]:
        """Run labels ``run1 .. runk``."""
        return self.config.run_ids

    def history(self) -> CaptureHistory:
        """Capture history under perfect entity resolution.

        Rows are the entities found by at least one run, in entity order, with
        their true identifiers; never-detected entities are dropped.  Every
        run costs ``config.cost_per_run``.
        """
        if self.n_runs == 0:
            rows = np.zeros(0, dtype=np.int64)
        else:
            rows = np.flatnonzero(self.detected.any(axis=1))
        ids = tuple(f"e{i:06d}" for i in rows.tolist())
        costs = (self.config.cost_per_run,) * self.n_runs
        return CaptureHistory(self.counts[rows], ids, self.run_ids, costs)

    # ----------------------------------------------------------------- records

    @cached_property
    def canonical_records(self) -> tuple[Record, ...]:
        """Clean record of every entity: true id, canonical name, URL and city.

        The name comes from :func:`entity_names`, the URL is
        ``https://<slug>.example`` with ``<slug>`` the lower-cased, hyphenated
        name, and the location is one of a fixed list of large cities.  Names
        and URLs are unique.
        """
        names = entity_names(self.n_entities, self.name_seed)
        cities = _entity_cities(self.n_entities, self.name_seed)
        return tuple(
            Record(id=uid, name=name, url=f"https://{_slug(name)}.example", location=city)
            for uid, name, city in zip(self.entity_ids, names, cities, strict=True)
        )

    def _run_members(self) -> list[list[int]]:
        return [np.flatnonzero(self.detected[:, t]).tolist() for t in range(self.n_runs)]

    def runs(self, rng: np.random.Generator, include_ids: bool = False) -> tuple[Run, ...]:
        """Emit the runs as unresolved records.

        Run ``t`` holds one record per entity it detected, in entity order,
        with ``count`` equal to the number of times the run returned it.  The
        record's name is the canonical name, replaced with probability
        ``config.name_noise`` by :func:`perturb_name` of it.  With probability
        ``config.url_rate`` the record carries the canonical URL; otherwise it
        has a name and a location only.  The true identity of each record is
        given by :meth:`truth_ids`.

        Parameters
        ----------
        rng:
            Source of randomness for the name noise and the URL indicator.
        include_ids:
            Put the true entity id in ``Record.id`` (resolved input).  The
            default leaves it empty so that entity resolution has work to do.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        canonical = self.canonical_records
        config = self.config
        out: list[Run] = []
        for t, members in enumerate(self._run_members()):
            noisy = (rng.random(len(members)) < config.name_noise).tolist()
            with_url = (rng.random(len(members)) < config.url_rate).tolist()
            copies = self.counts[members, t].tolist()
            records: list[Record] = []
            for i, is_noisy, has_url, count in zip(members, noisy, with_url, copies, strict=True):
                clean = canonical[i]
                name = clean.name if clean.name is not None else ""
                records.append(
                    Record(
                        id=clean.id if include_ids else None,
                        name=perturb_name(name, rng) if is_noisy else name,
                        url=clean.url if has_url else None,
                        location=clean.location,
                        count=count,
                    )
                )
            out.append(Run(self.run_ids[t], tuple(records), config.cost_per_run))
        return tuple(out)

    def truth_ids(self) -> dict[str, tuple[str, ...]]:
        """True entity id of every emitted record, for scoring entity resolution.

        Maps each run id to a tuple aligned with ``Run.records`` of the
        corresponding run returned by :meth:`runs`: element ``j`` is the true
        id of record ``j``.  The alignment does not depend on the random
        generator passed to :meth:`runs`.
        """
        ids = self.entity_ids
        return {
            run_id: tuple(ids[i] for i in members)
            for run_id, members in zip(self.run_ids, self._run_members(), strict=True)
        }


# -------------------------------------------------------------------- simulation


def _draw_discoverability(config: WorldConfig, rng: np.random.Generator) -> FloatArray:
    """Draw ``w`` with mean exactly 1 (computed on the log scale to avoid overflow)."""
    n = config.n_entities
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if config.heterogeneity == "lognormal":
            log_w = config.sigma * rng.standard_normal(n)
        elif config.heterogeneity == "zipf":
            ranks = rng.permutation(n).astype(np.float64) + 1.0
            log_w = -config.zipf_exponent * np.log(ranks)
        else:
            return np.ones(n, dtype=np.float64)
        weights: FloatArray = np.exp(log_w - np.max(log_w))
        weights /= weights.mean()
    if not bool(np.all(np.isfinite(weights))):
        raise SimulationError(
            "the discoverabilities are not finite; reduce sigma or zipf_exponent "
            f"(sigma={config.sigma:g}, zipf_exponent={config.zipf_exponent:g})"
        )
    return weights


def simulate_world(config: WorldConfig, rng: np.random.Generator) -> World:
    """Draw one world from ``config``.

    The steps are: draw the discoverabilities ``w_i`` (mean 1); solve the
    efforts ``e_t`` with :func:`solve_efforts` so that
    ``mean_i(1 - exp(-e_t * w_i))`` equals the target of run ``t``; draw the
    detections through the Gaussian copula described in the module docstring;
    and, independently for every detection, return the entity twice with
    probability ``config.duplicate_rate``.

    Parameters
    ----------
    config:
        World parameters.
    rng:
        Source of randomness; the result is a deterministic function of the
        configuration and the generator state.

    Returns
    -------
    World
        The truth (``discoverability``, ``detection_prob``) and the outcome
        (``detected``, ``counts``), including entities that no run found.

    Raises
    ------
    SimulationError
        If a mean detection target cannot be reached with a finite effort, or
        if ``max(n_entities, 1) * max(n_runs, 1)`` exceeds :data:`MAX_CELLS`.
    """
    if not isinstance(config, WorldConfig):
        raise TypeError("config must be a WorldConfig")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    cells = max(config.n_entities, 1) * max(config.n_runs, 1)
    if cells > MAX_CELLS:
        raise SimulationError(
            f"a world of {config.n_entities} entities and {config.n_runs} runs needs {cells} "
            f"cells; the simulator allocates at most {MAX_CELLS}"
        )
    try:
        return _simulate(config, rng)
    except MemoryError:
        raise SimulationError(
            f"not enough memory for {config.n_entities} entities and {config.n_runs} runs"
        ) from None


def _simulate(config: WorldConfig, rng: np.random.Generator) -> World:
    n, k = config.n_entities, config.n_runs
    weights = _draw_discoverability(config, rng)
    if n == 0 or k == 0:
        return World(
            config,
            weights,
            np.zeros((n, k), dtype=np.float64),
            np.zeros((n, k), dtype=np.bool_),
            np.zeros((n, k), dtype=np.int64),
        )

    efforts = solve_efforts(weights, config.detection_targets)
    with np.errstate(over="ignore"):
        # An overflowing product e_t * w_i is inf and gives the correct limit p = 1.
        prob: FloatArray = -np.expm1(-np.multiply.outer(weights, efforts))
    if config.rho > 0.0:
        _, group_index = np.unique(np.asarray(config.run_groups), return_inverse=True)
        shared = rng.standard_normal((n, int(np.max(group_index)) + 1))
        latent = math.sqrt(config.rho) * shared[:, group_index.ravel()]
        latent += math.sqrt(1.0 - config.rho) * rng.standard_normal((n, k))
        uniform: FloatArray = np.asarray(special.ndtr(latent), dtype=np.float64)
    else:
        uniform = rng.random((n, k))
    detected: BoolArray = uniform < prob
    counts: IntArray = detected.astype(np.int64)
    if config.duplicate_rate > 0.0:
        counts += detected & (rng.random((n, k)) < config.duplicate_rate)
    return World(config, weights, prob, detected, counts)
