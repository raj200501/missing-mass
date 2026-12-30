"""Tests for the closed-world simulator."""

from __future__ import annotations

import math
import time
import warnings
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass import simulate as simulate_module
from missing_mass.core import MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.simulate import (
    LEGAL_SUFFIXES,
    MAX_CELLS,
    SimulationError,
    World,
    WorldConfig,
    entity_names,
    perturb_name,
    simulate_world,
    solve_efforts,
)


def _world(seed: int = 7, **kwargs: Any) -> World:
    return simulate_world(WorldConfig(**kwargs), np.random.default_rng(seed))


def _overlap(world: World, a: int, b: int) -> int:
    return int(np.count_nonzero(world.detected[:, a] & world.detected[:, b]))


# ------------------------------------------------------------------ reproducibility


def test_fixed_seed_reproduces_the_world() -> None:
    kwargs: dict[str, Any] = {"n_entities": 500, "rho": 0.4, "duplicate_rate": 0.2}
    first, second, other = _world(3, **kwargs), _world(3, **kwargs), _world(4, **kwargs)
    np.testing.assert_array_equal(first.discoverability, second.discoverability)
    np.testing.assert_array_equal(first.detection_prob, second.detection_prob)
    np.testing.assert_array_equal(first.detected, second.detected)
    np.testing.assert_array_equal(first.counts, second.counts)
    assert not np.array_equal(first.detected, other.detected)


def test_runs_are_reproducible_for_a_fixed_generator_seed() -> None:
    world = _world(n_entities=300, name_noise=0.5, url_rate=0.5)
    assert world.runs(np.random.default_rng(1)) == world.runs(np.random.default_rng(1))
    assert world.runs(np.random.default_rng(1)) != world.runs(np.random.default_rng(2))


def test_world_arrays_are_read_only() -> None:
    world = _world(n_entities=20)
    with pytest.raises(ValueError, match="read-only"):
        world.detected[0, 0] = True


# -------------------------------------------------------------------- marginals


@pytest.mark.parametrize("heterogeneity", ["none", "lognormal", "zipf"])
@pytest.mark.parametrize("target", [0.05, 0.3, 0.8])
def test_mean_detection_matches_target(heterogeneity: str, target: float) -> None:
    n = 40_000
    world = _world(n_entities=n, n_runs=4, heterogeneity=heterogeneity, mean_detection=target)
    np.testing.assert_allclose(world.discoverability.mean(), 1.0, rtol=1e-12)
    np.testing.assert_allclose(world.detection_prob.mean(axis=0), target, rtol=1e-10)
    # Given w, the run size is a sum of independent Bernoulli(p_i): its
    # variance is at most N * m * (1 - m).
    tolerance = 4.5 * math.sqrt(target * (1.0 - target) / n)
    assert np.all(np.abs(world.detected.mean(axis=0) - target) < tolerance)


def test_one_target_per_run() -> None:
    targets = (0.1, 0.5, 0.25)
    world = _world(n_entities=30_000, n_runs=3, mean_detection=targets, sigma=1.5)
    np.testing.assert_allclose(world.detection_prob.mean(axis=0), targets, rtol=1e-10)
    np.testing.assert_allclose(world.detected.mean(axis=0), targets, atol=0.015)


def test_detection_probability_formula() -> None:
    world = _world(n_entities=2_000, n_runs=2, mean_detection=(0.2, 0.6))
    efforts = solve_efforts(world.discoverability, (0.2, 0.6))
    expected = 1.0 - np.exp(-np.outer(world.discoverability, efforts))
    np.testing.assert_allclose(world.detection_prob, expected, rtol=1e-12)
    assert np.all((world.detection_prob > 0.0) & (world.detection_prob < 1.0))


def test_marginals_do_not_depend_on_rho() -> None:
    n, target = 60_000, 0.3
    tolerance = 4.5 * math.sqrt(target * (1.0 - target) / n)
    reference = _world(11, n_entities=n, mean_detection=target, rho=0.0)
    for rho in (0.3, 0.9, 1.0):
        world = _world(11, n_entities=n, mean_detection=target, rho=rho)
        np.testing.assert_array_equal(world.discoverability, reference.discoverability)
        np.testing.assert_array_equal(world.detection_prob, reference.detection_prob)
        assert np.all(np.abs(world.detected.mean(axis=0) - target) < tolerance)


# ------------------------------------------------------------------- dependence


def test_independent_runs_overlap_as_expected() -> None:
    n, p = 50_000, 0.3
    world = _world(n_entities=n, n_runs=4, heterogeneity="none", mean_detection=p, rho=0.0)
    sizes = world.detected.sum(axis=0)
    tolerance = 5.0 * math.sqrt(n * p * p * (1.0 - p * p))
    for a in range(4):
        for b in range(a + 1, 4):
            assert abs(_overlap(world, a, b) - sizes[a] * sizes[b] / n) < tolerance


def test_rho_raises_overlap_within_groups_only() -> None:
    n, p = 50_000, 0.3
    world = _world(n_entities=n, n_runs=4, heterogeneity="none", mean_detection=p, rho=0.6)
    assert world.config.run_groups == (0, 0, 1, 1)
    sizes = world.detected.sum(axis=0)
    sd = math.sqrt(n * p * p * (1.0 - p * p))
    for a, b in ((0, 1), (2, 3)):
        assert _overlap(world, a, b) - sizes[a] * sizes[b] / n > 20.0 * sd
    for a, b in ((0, 2), (0, 3), (1, 2), (1, 3)):
        assert abs(_overlap(world, a, b) - sizes[a] * sizes[b] / n) < 5.0 * sd


def test_custom_groups_decide_which_runs_are_dependent() -> None:
    n, p = 50_000, 0.3
    world = _world(
        n_entities=n, n_runs=4, heterogeneity="none", mean_detection=p, rho=0.6, groups=(5, 9, 5, 9)
    )
    sizes = world.detected.sum(axis=0)
    sd = math.sqrt(n * p * p * (1.0 - p * p))
    assert _overlap(world, 0, 2) - sizes[0] * sizes[2] / n > 20.0 * sd
    assert _overlap(world, 1, 3) - sizes[1] * sizes[3] / n > 20.0 * sd
    assert abs(_overlap(world, 0, 1) - sizes[0] * sizes[1] / n) < 5.0 * sd


def test_rho_one_makes_grouped_runs_identical() -> None:
    world = _world(n_entities=5_000, n_runs=4, heterogeneity="none", rho=1.0)
    np.testing.assert_array_equal(world.detected[:, 0], world.detected[:, 1])
    np.testing.assert_array_equal(world.detected[:, 2], world.detected[:, 3])
    assert not np.array_equal(world.detected[:, 0], world.detected[:, 2])


def test_default_groups_pair_consecutive_runs() -> None:
    assert WorldConfig(n_runs=5).run_groups == (0, 0, 1, 1, 2)
    assert WorldConfig(n_runs=0).run_groups == ()


# ---------------------------------------------------------------- heterogeneity


@pytest.mark.parametrize("sigma", [0.5, 1.0])
def test_lognormal_coefficient_of_variation(sigma: float) -> None:
    world = _world(n_entities=200_000, n_runs=1, heterogeneity="lognormal", sigma=sigma)
    w = world.discoverability
    expected = math.sqrt(math.exp(sigma**2) - 1.0)
    assert float(w.std() / w.mean()) == pytest.approx(expected, rel=0.06)
    assert float(np.log(w).std()) == pytest.approx(sigma, rel=0.01)
    assert np.all(w > 0.0)


@pytest.mark.parametrize("exponent", [0.5, 1.0, 1.7])
def test_zipf_rank_size_law(exponent: float) -> None:
    n = 5_000
    world = _world(n_entities=n, n_runs=1, heterogeneity="zipf", zipf_exponent=exponent)
    w = world.discoverability
    ordered = np.sort(w)[::-1]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    np.testing.assert_allclose(ordered / ordered[0], ranks**-exponent, rtol=1e-9)
    np.testing.assert_allclose(w.mean(), 1.0, rtol=1e-12)
    # The ranks are assigned at random, not in entity order.
    assert not np.array_equal(w, ordered)


def test_no_heterogeneity_gives_equal_probabilities() -> None:
    world = _world(n_entities=1_000, heterogeneity="none", mean_detection=0.35)
    np.testing.assert_array_equal(world.discoverability, np.ones(1_000))
    np.testing.assert_allclose(world.detection_prob, 0.35, rtol=1e-12)
    zero_sigma = _world(n_entities=1_000, heterogeneity="lognormal", sigma=0.0)
    np.testing.assert_array_equal(zero_sigma.discoverability, np.ones(1_000))


# ----------------------------------------------------------------------- efforts


def test_solve_efforts_closed_form_for_equal_weights() -> None:
    targets = np.array([0.01, 0.5, 0.999])
    efforts = solve_efforts(np.ones(100), targets)
    np.testing.assert_allclose(efforts, -np.log1p(-targets), rtol=1e-12)
    assert solve_efforts(np.ones(3), []).shape == (0,)


def test_solve_efforts_is_monotone_and_handles_repeated_targets() -> None:
    weights = np.random.default_rng(0).lognormal(sigma=2.0, size=3_000)
    efforts = solve_efforts(weights, [0.6, 0.1, 0.6, 0.3])
    assert efforts[0] == efforts[2]
    assert efforts[1] < efforts[3] < efforts[0]
    achieved = (1.0 - np.exp(-np.outer(weights, efforts))).mean(axis=0)
    np.testing.assert_allclose(achieved, [0.6, 0.1, 0.6, 0.3], rtol=1e-10)


def test_solve_efforts_falls_back_to_bisection(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = np.random.default_rng(1).lognormal(sigma=3.0, size=4_000)
    weights /= weights.mean()
    targets = np.array([0.002, 0.4, 0.97])
    reference = solve_efforts(weights, targets)
    monkeypatch.setattr(simulate_module, "_NEWTON_STEPS", 0)
    bisected = solve_efforts(weights, targets)
    np.testing.assert_allclose(bisected, reference, rtol=1e-10)
    achieved = (1.0 - np.exp(-np.outer(bisected, weights))).mean(axis=1)
    np.testing.assert_allclose(achieved, targets, rtol=1e-10)


def test_solve_efforts_is_accurate_for_a_large_population() -> None:
    weights = np.random.default_rng(2).lognormal(sigma=1.0, size=300_000)
    targets = np.array([0.001, 0.2, 0.9])
    efforts = solve_efforts(weights, targets)
    achieved = -np.expm1(-np.outer(efforts, weights)).mean(axis=1)
    np.testing.assert_allclose(achieved, targets, rtol=1e-11)


@pytest.mark.parametrize(
    ("weights", "targets"),
    [
        ([1.0, 0.0, 0.0, 0.0], [0.5]),
        ([], [0.5]),
        ([1.0, -1.0], [0.5]),
        ([1.0, math.nan], [0.5]),
        ([0.0, 0.0], [0.5]),
        ([1.0, 1.0], [1.0]),
        ([1.0, 1.0], [0.0]),
        ([1.0, 1.0], [math.nan]),
    ],
)
def test_solve_efforts_rejects_impossible_input(weights: list[float], targets: list[float]) -> None:
    with pytest.raises(SimulationError):
        solve_efforts(np.array(weights, dtype=np.float64), targets)


def test_extreme_heterogeneity_fails_with_a_package_error() -> None:
    config = WorldConfig(n_entities=1_000, heterogeneity="zipf", zipf_exponent=500.0)
    with pytest.raises(SimulationError) as excinfo:
        simulate_world(config, np.random.default_rng(0))
    assert isinstance(excinfo.value, MissingMassError)
    assert isinstance(excinfo.value, ValueError)


def test_oversized_world_is_refused_before_allocating() -> None:
    for config in (
        WorldConfig(n_entities=10**13, n_runs=0),
        WorldConfig(n_entities=10**8, n_runs=50),
        WorldConfig(n_entities=MAX_CELLS + 1, n_runs=1),
    ):
        with pytest.raises(SimulationError, match="at most"):
            simulate_world(config, np.random.default_rng(0))


@pytest.mark.parametrize("sigma", [5.0, 30.0])
def test_large_sigma_never_produces_non_finite_values(sigma: float) -> None:
    config = WorldConfig(n_entities=2_000, sigma=sigma, mean_detection=0.05)
    try:
        world = simulate_world(config, np.random.default_rng(0))
    except SimulationError:
        return
    assert np.all(np.isfinite(world.discoverability))
    assert np.all(np.isfinite(world.detection_prob))
    np.testing.assert_allclose(world.detection_prob.mean(axis=0), 0.05, rtol=1e-8)


# ------------------------------------------------------------- truth and history


def test_recall_figures() -> None:
    world = _world(n_entities=3_000, n_runs=5)
    found = world.detected.any(axis=1)
    assert world.n_entities == 3_000
    assert world.n_found == int(found.sum())
    assert world.true_recall == world.n_found / 3_000
    curve = [world.recall_after(t) for t in range(6)]
    assert curve[0] == 0.0
    assert curve[-1] == world.true_recall
    assert curve == sorted(curve)
    assert curve[1] == pytest.approx(float(world.detected[:, 0].mean()))
    for bad in (-1, 6, 1.5, True):
        with pytest.raises(ValueError, match="t must be"):
            world.recall_after(bad)  # type: ignore[arg-type]


def test_history_agrees_with_detected() -> None:
    world = _world(n_entities=2_000, n_runs=4, duplicate_rate=0.3, cost_per_run=2.5)
    history = world.history()
    found = np.flatnonzero(world.detected.any(axis=1))
    assert 0 < len(found) < 2_000
    assert isinstance(history, CaptureHistory)
    assert history.n_observed == world.n_found == len(found)
    assert history.n_runs == 4
    np.testing.assert_array_equal(history.incidence, world.detected[found])
    np.testing.assert_array_equal(history.counts, world.counts[found])
    np.testing.assert_array_equal(history.run_sizes, world.detected.sum(axis=0))
    assert history.entity_ids == tuple(f"e{i:06d}" for i in found)
    assert history.entity_ids == tuple(world.entity_ids[i] for i in found)
    assert history.run_ids == ("run1", "run2", "run3", "run4")
    assert history.costs == (2.5, 2.5, 2.5, 2.5)


def test_duplicates_only_where_detected() -> None:
    world = _world(n_entities=20_000, n_runs=3, duplicate_rate=0.25)
    np.testing.assert_array_equal(world.counts > 0, world.detected)
    assert set(np.unique(world.counts).tolist()) == {0, 1, 2}
    share = float((world.counts == 2).sum() / world.detected.sum())
    assert share == pytest.approx(0.25, abs=0.02)
    assert world.history().has_multiplicity
    clean = _world(n_entities=2_000, duplicate_rate=0.0)
    assert int(clean.counts.max()) == 1
    assert not clean.history().has_multiplicity
    always = _world(n_entities=500, duplicate_rate=1.0)
    np.testing.assert_array_equal(always.counts, 2 * always.detected)


def test_large_world_is_fast() -> None:
    config = WorldConfig(n_entities=100_000, n_runs=8, rho=0.3, duplicate_rate=0.1)
    start = time.perf_counter()
    world = simulate_world(config, np.random.default_rng(0))
    simulated = time.perf_counter()
    history = world.history()
    done = time.perf_counter()
    assert history.n_observed == world.n_found
    assert done - simulated < 1.0
    assert simulated - start < 3.0


# ----------------------------------------------------------------------- records


def test_runs_round_trip_to_the_same_incidence() -> None:
    world = _world(n_entities=800, n_runs=4, duplicate_rate=0.2, name_noise=0.0, url_rate=1.0)
    by_url = {record.url: str(record.id) for record in world.canonical_records}
    by_name = {record.name: str(record.id) for record in world.canonical_records}
    assert len(by_url) == len(by_name) == 800
    runs = world.runs(np.random.default_rng(5))
    truth = world.truth_ids()
    assert [run.run_id for run in runs] == list(world.run_ids)
    keys: list[list[str]] = []
    for run in runs:
        assert run.cost == 1.0
        ids = [by_url[record.url] for record in run.records]
        assert ids == [by_name[record.name] for record in run.records]
        assert tuple(ids) == truth[run.run_id]
        assert all(record.id is None for record in run.records)
        keys.append(
            [uid for uid, rec in zip(ids, run.records, strict=True) for _ in range(rec.count)]
        )
    rebuilt = CaptureHistory.from_runs(keys, run_ids=world.run_ids)
    reference = world.history()
    assert set(rebuilt.entity_ids) == set(reference.entity_ids)
    order = [rebuilt.entity_ids.index(uid) for uid in reference.entity_ids]
    np.testing.assert_array_equal(rebuilt.counts[order], reference.counts)


def test_runs_can_carry_true_ids() -> None:
    world = _world(n_entities=200, name_noise=1.0, url_rate=0.0)
    runs = world.runs(np.random.default_rng(0), include_ids=True)
    truth = world.truth_ids()
    for run in runs:
        assert tuple(record.id for record in run.records) == truth[run.run_id]
        assert all(record.url is None for record in run.records)
        assert all(record.location for record in run.records)


def test_name_noise_and_url_rate_are_respected() -> None:
    world = _world(n_entities=6_000, n_runs=3, mean_detection=0.5, name_noise=0.3, url_rate=0.7)
    canonical = {record.id: record for record in world.canonical_records}
    runs = world.runs(np.random.default_rng(9))
    truth = world.truth_ids()
    total = changed = with_url = 0
    for run in runs:
        for record, uid in zip(run.records, truth[run.run_id], strict=True):
            clean = canonical[uid]
            total += 1
            changed += record.name != clean.name
            with_url += record.url is not None
            assert record.name
            assert record.location == clean.location
            assert record.url in (None, clean.url)
    assert total == int(world.detected.sum())
    assert changed / total == pytest.approx(0.3, abs=0.02)
    assert with_url / total == pytest.approx(0.7, abs=0.02)


def test_canonical_records_are_well_formed() -> None:
    world = _world(n_entities=4_000, n_runs=1)
    records = world.canonical_records
    assert [record.id for record in records] == list(world.entity_ids)
    assert world.entity_ids[123] == "e000123"
    urls = [record.url for record in records]
    assert len(set(urls)) == 4_000
    assert all(url is not None and url.startswith("https://") for url in urls)
    assert all(url is not None and url.endswith(".example") for url in urls)
    assert len({record.location for record in records}) > 10
    assert [record.name for record in records] == entity_names(4_000, 0)


@given(name=st.text(max_size=30), seed=st.integers(min_value=0, max_value=2**32 - 1))
@settings(max_examples=200, deadline=None)
def test_perturbed_name_always_differs(name: str, seed: int) -> None:
    out = perturb_name(name, np.random.default_rng(seed))
    assert out != name
    assert out.strip()


def test_perturbation_covers_every_kind_of_edit() -> None:
    rng = np.random.default_rng(0)
    name = "Northwind Analytics"
    variants = {perturb_name(name, rng) for _ in range(400)}
    assert name not in variants
    assert any(v.rstrip(".").endswith(LEGAL_SUFFIXES) for v in variants)
    assert name.upper() in variants
    assert name.lower() in variants
    assert any(len(v) == len(name) - 1 for v in variants)
    assert any(len(v) == len(name) + 1 and v.lower() != name.lower() for v in variants)
    assert name + "." in variants
    dropped = {perturb_name("Northwind Analytics Ltd", rng) for _ in range(200)}
    assert name in dropped


# ------------------------------------------------------------------------- names


def test_entity_names_are_unique_and_deterministic() -> None:
    names = entity_names(5_000, seed=1)
    assert len(names) == 5_000
    assert len({name.lower() for name in names}) == 5_000
    assert names == entity_names(5_000, seed=1)
    assert names[:700] == entity_names(700, seed=1)
    assert names != entity_names(5_000, seed=2)
    assert all(len(name.split()) == 2 for name in names[:3_000])
    assert all(len(name.split()) == 3 for name in names[3_000:])
    assert entity_names(0, seed=1) == []


def test_entity_names_stay_unique_beyond_the_word_lists() -> None:
    names = entity_names(130_000, seed=0)
    assert len({name.lower() for name in names}) == 130_000
    assert names[-1].split()[-1].isdigit()


@pytest.mark.parametrize(("n", "seed"), [(-1, 0), (1.5, 0), (True, 0), (3, -1), (3, "a"), (3, 0.5)])
def test_entity_names_reject_bad_arguments(n: Any, seed: Any) -> None:
    with pytest.raises(ValueError, match="must be"):
        entity_names(n, seed)


# ----------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_entities": -1},
        {"n_entities": 10.5},
        {"n_entities": True},
        {"n_entities": "10"},
        {"n_runs": -2},
        {"n_runs": 2.0},
        {"heterogeneity": "gamma"},
        {"heterogeneity": None},
        {"sigma": -0.1},
        {"sigma": math.inf},
        {"sigma": math.nan},
        {"zipf_exponent": -1.0},
        {"zipf_exponent": math.inf},
        {"mean_detection": 0.0},
        {"mean_detection": 1.0},
        {"mean_detection": -0.2},
        {"mean_detection": math.nan},
        {"mean_detection": "0.2"},
        {"mean_detection": None},
        {"mean_detection": (0.2, 0.3)},
        {"mean_detection": (0.2, 0.3, 0.4, 1.5)},
        {"mean_detection": (0.2, 0.3, 0.4, "x")},
        {"rho": -0.01},
        {"rho": 1.01},
        {"rho": math.nan},
        {"groups": (0, 1)},
        {"groups": (0, 0, 1, 1.5)},
        {"groups": "0011"},
        {"groups": 3},
        {"duplicate_rate": 1.2},
        {"duplicate_rate": -0.1},
        {"name_noise": 2.0},
        {"name_noise": math.nan},
        {"url_rate": -0.5},
        {"cost_per_run": -1.0},
        {"cost_per_run": math.inf},
        {"cost_per_run": "free"},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        WorldConfig(**kwargs)


def test_config_normalises_its_values() -> None:
    config = WorldConfig(
        n_entities=np.int64(10),  # type: ignore[arg-type]
        n_runs=3,
        mean_detection=[0.1, 0.2, 0.3],  # type: ignore[arg-type]
        groups=[0, 1, 1],  # type: ignore[arg-type]
        rho=1,
    )
    assert type(config.n_entities) is int
    assert config.mean_detection == (0.1, 0.2, 0.3)
    assert config.detection_targets == (0.1, 0.2, 0.3)
    assert config.groups == (0, 1, 1)
    assert config.rho == 1.0
    assert config.run_ids == ("run1", "run2", "run3")
    assert WorldConfig(n_runs=2, mean_detection=0.4).detection_targets == (0.4, 0.4)
    assert hash(config) == hash(config)


def test_simulate_world_checks_argument_types() -> None:
    with pytest.raises(TypeError, match="WorldConfig"):
        simulate_world({"n_entities": 3}, np.random.default_rng(0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Generator"):
        simulate_world(WorldConfig(), 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Generator"):
        _world(n_entities=5).runs(0)  # type: ignore[arg-type]


def test_world_rejects_inconsistent_arrays() -> None:
    world = _world(n_entities=10, n_runs=2)
    with pytest.raises(ValueError, match="shape"):
        World(
            world.config,
            world.discoverability[:5],
            world.detection_prob,
            world.detected,
            world.counts,
        )
    with pytest.raises(ValueError, match="shape"):
        World(
            world.config,
            world.discoverability,
            world.detection_prob,
            world.detected[:, :1],
            world.counts,
        )
    with pytest.raises(ValueError, match="counts"):
        World(
            world.config,
            world.discoverability,
            world.detection_prob,
            world.detected,
            world.counts + 1,
        )


# -------------------------------------------------------------------- edge cases


@pytest.mark.parametrize("heterogeneity", ["none", "lognormal", "zipf"])
def test_empty_population(heterogeneity: str) -> None:
    world = _world(n_entities=0, n_runs=3, heterogeneity=heterogeneity, rho=0.5, duplicate_rate=0.5)
    assert world.detected.shape == world.counts.shape == world.detection_prob.shape == (0, 3)
    assert world.n_entities == 0
    assert world.n_found == 0
    assert math.isnan(world.true_recall)
    assert math.isnan(world.recall_after(2))
    history = world.history()
    assert (history.n_observed, history.n_runs) == (0, 3)
    assert history.costs == (1.0, 1.0, 1.0)
    runs = world.runs(np.random.default_rng(0))
    assert [run.records for run in runs] == [(), (), ()]
    assert world.truth_ids() == {"run1": (), "run2": (), "run3": ()}
    assert world.canonical_records == ()


def test_no_runs() -> None:
    world = _world(n_entities=50, n_runs=0)
    assert world.detected.shape == (50, 0)
    assert world.n_found == 0
    assert world.true_recall == 0.0
    assert world.recall_after(0) == 0.0
    history = world.history()
    assert (history.n_observed, history.n_runs) == (0, 0)
    assert world.runs(np.random.default_rng(0)) == ()
    assert world.truth_ids() == {}
    assert len(world.canonical_records) == 50


def test_empty_population_without_runs() -> None:
    world = _world(n_entities=0, n_runs=0, mean_detection=())
    assert world.detected.shape == (0, 0)
    assert math.isnan(world.true_recall)
    assert world.history().n_observed == 0
    assert world.runs(np.random.default_rng(0)) == ()


def test_single_entity_and_single_run() -> None:
    world = _world(n_entities=1, n_runs=1, heterogeneity="zipf", mean_detection=0.999, rho=0.5)
    assert world.detection_prob[0, 0] == pytest.approx(0.999)
    assert world.true_recall in (0.0, 1.0)
    assert world.history().n_runs == 1


@given(
    n_entities=st.integers(min_value=0, max_value=60),
    n_runs=st.integers(min_value=0, max_value=6),
    heterogeneity=st.sampled_from(["none", "lognormal", "zipf"]),
    target=st.floats(min_value=0.01, max_value=0.99),
    rho=st.floats(min_value=0.0, max_value=1.0),
    duplicate_rate=st.floats(min_value=0.0, max_value=1.0),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
@settings(max_examples=60, deadline=None)
def test_world_invariants(
    n_entities: int,
    n_runs: int,
    heterogeneity: str,
    target: float,
    rho: float,
    duplicate_rate: float,
    seed: int,
) -> None:
    config = WorldConfig(
        n_entities=n_entities,
        n_runs=n_runs,
        heterogeneity=heterogeneity,
        mean_detection=target,
        rho=rho,
        duplicate_rate=duplicate_rate,
        name_noise=0.5,
    )
    world = simulate_world(config, np.random.default_rng(seed))
    assert world.detected.shape == world.counts.shape == world.detection_prob.shape
    assert world.detected.shape == (n_entities, n_runs)
    np.testing.assert_array_equal(world.counts > 0, world.detected)
    if n_entities and n_runs:
        np.testing.assert_allclose(world.detection_prob.mean(axis=0), target, rtol=1e-9)
    history = world.history()
    assert history.n_observed == world.n_found <= n_entities
    assert history.total_detections == int(world.counts.sum())
    runs = world.runs(np.random.default_rng(seed))
    truth = world.truth_ids()
    assert [len(run.records) for run in runs] == world.detected.sum(axis=0).tolist()
    assert [len(truth[run.run_id]) for run in runs] == [len(run.records) for run in runs]


# ------------------------------------------------------- numerically extreme input


@pytest.mark.parametrize(
    ("weights", "targets"),
    [
        ([1e308, 1e308], [0.5]),  # the mean of the weights overflows
        ([2.0, 2.0], [5e-324]),  # the lower end of the bracket underflows to zero
        ([1e-320, 1e-320], [0.5]),  # the root exceeds the largest double
    ],
)
def test_solve_efforts_fails_cleanly_when_the_root_is_not_representable(
    weights: list[float], targets: list[float]
) -> None:
    # These inputs used to loop forever or return an infinite effort.
    with pytest.raises(SimulationError, match=r"finite|representable"):
        solve_efforts(np.array(weights, dtype=np.float64), targets)


def test_solve_efforts_handles_badly_scaled_weights() -> None:
    weights = np.array([1e150, 2e150, 3e150, 4e-150])
    efforts = solve_efforts(weights, [0.5, 0.8])
    assert np.all(np.isfinite(efforts) & (efforts > 0.0))
    achieved = -np.expm1(-np.outer(efforts, weights)).mean(axis=1)
    np.testing.assert_allclose(achieved, [0.5, 0.8], rtol=1e-10)
    # Equal tiny weights: the root -log(1 - m) / w is large but representable.
    tiny = solve_efforts(np.full(3, 1e-300), [0.9])
    np.testing.assert_allclose(tiny, [-math.log(0.1) / 1e-300], rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heterogeneity": "zipf", "zipf_exponent": 86.0, "mean_detection": 0.9},
        {"heterogeneity": "zipf", "zipf_exponent": 82.0, "mean_detection": 0.5},
        {"heterogeneity": "lognormal", "sigma": 60.0, "mean_detection": 0.5},
        {"mean_detection": 5e-324},
        {"mean_detection": 1.0 - 1e-16},
    ],
)
def test_extreme_worlds_emit_no_numerical_warnings(kwargs: dict[str, Any]) -> None:
    config = WorldConfig(n_entities=5_000, n_runs=2, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            world = simulate_world(config, np.random.default_rng(0))
        except SimulationError:
            return
    assert np.all(np.isfinite(world.detection_prob))
    assert np.all((world.detection_prob >= 0.0) & (world.detection_prob <= 1.0))
    np.testing.assert_allclose(
        world.detection_prob.mean(axis=0), config.detection_targets, rtol=1e-9
    )


def test_world_does_not_freeze_the_arrays_of_the_caller() -> None:
    weights = np.ones(3)
    prob = np.full((3, 1), 0.5)
    detected = np.array([[True], [False], [True]])
    counts = np.array([[2], [0], [1]], dtype=np.int64)
    world = World(WorldConfig(n_entities=3, n_runs=1), weights, prob, detected, counts)
    assert all(a.flags.writeable for a in (weights, prob, detected, counts))
    assert not world.counts.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        world.discoverability[0] = 2.0
    assert world.history().counts.tolist() == [[2], [1]]


def test_world_rejects_negative_counts() -> None:
    world = _world(n_entities=10, n_runs=2)
    negative = np.where(world.detected, world.counts, -1)
    with pytest.raises(ValueError, match="counts"):
        World(world.config, world.discoverability, world.detection_prob, world.detected, negative)


def test_too_many_runs_are_refused_even_without_entities() -> None:
    config = WorldConfig(n_entities=0, n_runs=MAX_CELLS + 1)
    with pytest.raises(SimulationError, match="at most"):
        simulate_world(config, np.random.default_rng(0))


def test_within_group_overlap_matches_the_bivariate_normal_probability() -> None:
    # P(both runs detect) = Phi_2(c, c; rho) with c = Phi^{-1}(p).  For
    # rho = 0.5 and p = 0.5 the orthant probability is 1/4 + asin(rho) / (2 pi) = 1/3.
    n = 200_000
    world = _world(5, n_entities=n, n_runs=4, heterogeneity="none", mean_detection=0.5, rho=0.5)
    expected = 0.25 + math.asin(0.5) / (2.0 * math.pi)
    assert expected == pytest.approx(1.0 / 3.0)
    tolerance = 4.5 * math.sqrt(expected * (1.0 - expected) / n)
    for a, b in ((0, 1), (2, 3)):
        assert abs(_overlap(world, a, b) / n - expected) < tolerance
    for a, b in ((0, 2), (1, 3)):
        assert abs(_overlap(world, a, b) / n - 0.25) < 4.5 * math.sqrt(0.25 * 0.75 / n)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heterogeneity": "lognormal", "sigma": 1e308},
        {"heterogeneity": "zipf", "zipf_exponent": 1e308},
    ],
)
def test_overflowing_shape_parameters_fail_with_a_package_error(kwargs: dict[str, Any]) -> None:
    config = WorldConfig(n_entities=200, n_runs=2, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(SimulationError, match="sigma or zipf_exponent"):
            simulate_world(config, np.random.default_rng(0))


def test_world_rejects_malformed_values() -> None:
    world = _world(n_entities=10, n_runs=2)
    args = (world.discoverability, world.detection_prob, world.detected, world.counts)
    with pytest.raises(TypeError, match="WorldConfig"):
        World({"n_entities": 10}, *args)  # type: ignore[arg-type]
    bad_weights = world.discoverability.copy()
    bad_weights[0] = math.nan
    with pytest.raises(ValueError, match="discoverability"):
        World(world.config, bad_weights, *args[1:])
    for value in (math.nan, 1.5, -0.1):
        bad_prob = world.detection_prob.copy()
        bad_prob[0, 0] = value
        with pytest.raises(ValueError, match="detection_prob"):
            World(world.config, world.discoverability, bad_prob, world.detected, world.counts)
