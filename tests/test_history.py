"""Capture histories: construction and sufficient statistics."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass import CaptureHistory

# Three runs over five restaurants; "a" is returned twice by the first run.
RUNS = [["a", "b", "c", "a"], ["b", "c", "d"], ["c", "e"]]


def test_from_runs_builds_counts_in_first_appearance_order() -> None:
    h = CaptureHistory.from_runs(RUNS, run_ids=["q1", "q2", "q3"], costs=[1.0, 2.0, 3.0])
    assert h.entity_ids == ("a", "b", "c", "d", "e")
    assert h.counts.tolist() == [[2, 0, 0], [1, 1, 0], [1, 1, 1], [0, 1, 0], [0, 0, 1]]
    assert h.n_runs == 3
    assert h.n_observed == 5
    assert h.costs == (1.0, 2.0, 3.0)
    assert h.has_multiplicity


def test_frequency_counts_and_sequential_statistics() -> None:
    h = CaptureHistory.from_runs(RUNS)
    # a: 1 run, b: 2 runs, c: 3 runs, d: 1 run, e: 1 run
    assert h.incidence_freq.tolist() == [0, 3, 1, 1]
    # total returns: a 2, b 2, c 3, d 1, e 1
    assert h.abundance_freq.tolist() == [0, 2, 2, 1]
    assert h.run_sizes.tolist() == [3, 3, 2]
    assert h.new_per_run.tolist() == [3, 1, 1]
    assert h.marked_before.tolist() == [0, 3, 4]
    assert h.recaptures.tolist() == [0, 2, 1]
    assert h.cumulative_observed.tolist() == [3, 4, 5]
    assert h.total_incidences == 8
    assert h.total_detections == 9
    assert h.overlap(0, 1) == 2
    assert h.overlap_matrix.tolist() == [[3, 2, 1], [2, 3, 1], [1, 1, 2]]


def test_pattern_counts_are_indexed_by_bitmask() -> None:
    h = CaptureHistory.from_runs(RUNS)
    # bit 0 = run 1, bit 1 = run 2, bit 2 = run 3
    expected = [0, 1, 1, 1, 1, 0, 0, 1]  # a=001, d=010, b=011, e=100, c=111
    assert h.pattern_counts.tolist() == expected
    assert int(h.pattern_counts.sum()) == h.n_observed


def test_from_patterns_round_trips() -> None:
    patterns = {(1, 0): 30, (0, 1): 20, (1, 1): 10}
    h = CaptureHistory.from_patterns(patterns)
    assert h.n_observed == 60
    assert h.run_sizes.tolist() == [40, 30]
    assert h.pattern_counts.tolist() == [0, 30, 20, 10]


def test_prefix_select_and_pool() -> None:
    h = CaptureHistory.from_runs(RUNS, costs=[1.0, 2.0, 3.0])
    first = h.prefix(1)
    assert first.n_observed == 3
    assert first.n_runs == 1
    assert first.costs == (1.0,)
    last = h.select_runs([2])
    assert last.entity_ids == ("c", "e")
    pooled = h.pool([[0, 1], [2]])
    assert pooled.run_ids == ("run1+run2", "run3")
    assert pooled.run_sizes.tolist() == [4, 2]
    assert pooled.costs == (3.0, 3.0)
    assert h.prefix(0).n_observed == 0


def test_empty_and_degenerate_histories() -> None:
    empty = CaptureHistory.from_runs([])
    assert empty.n_runs == 0
    assert empty.n_observed == 0
    assert empty.pattern_counts.tolist() == [0]
    no_entities = CaptureHistory.from_runs([[], []])
    assert no_entities.n_runs == 2
    assert no_entities.n_observed == 0
    assert no_entities.incidence_freq.tolist() == [0, 0, 0]
    assert no_entities.new_per_run.tolist() == [0, 0]
    assert no_entities.abundance_freq.tolist() == [0, 0, 0]


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        CaptureHistory(np.zeros((1, 2), dtype=np.int64), ("x",), ("r1", "r2"))
    with pytest.raises(ValueError, match="unique"):
        CaptureHistory(np.ones((1, 2), dtype=np.int64), ("x",), ("r", "r"))
    with pytest.raises(ValueError, match="non-negative"):
        CaptureHistory.from_runs([["a"]], costs=[-1.0])
    with pytest.raises(ValueError, match="2\\*\\*"):
        _ = CaptureHistory.from_matrix(np.ones((2, 21), dtype=np.int64)).pattern_counts


def test_from_matrix_drops_unseen_rows() -> None:
    h = CaptureHistory.from_matrix([[1, 0], [0, 0], [1, 1]])
    assert h.n_observed == 2


def test_resample_population_bootstrap_varies_the_number_of_entities() -> None:
    h = CaptureHistory.from_patterns({(1, 0): 30, (0, 1): 20, (1, 1): 10})
    rng = np.random.default_rng(7)
    sizes = [h.resample(rng, population=120).n_observed for _ in range(200)]
    assert min(sizes) < 60 < max(sizes)
    assert abs(float(np.mean(sizes)) - 60.0) < 2.0
    assert h.resample(rng).n_observed == 60
    with pytest.raises(ValueError, match="at least"):
        h.resample(rng, population=10)


@settings(max_examples=50, deadline=None)
@given(
    st.lists(st.lists(st.integers(min_value=0, max_value=30), max_size=40), min_size=1, max_size=6)
)
def test_statistics_are_consistent(runs: list[list[int]]) -> None:
    h = CaptureHistory.from_runs(runs)
    d = len({x for run in runs for x in run})
    assert h.n_observed == d
    assert int(h.incidence_freq.sum()) == d
    assert int(h.new_per_run.sum()) == d
    assert int(h.recaptures.sum()) == h.total_incidences - d
    assert h.total_detections == sum(len(r) for r in runs)
    assert int(np.sum(np.arange(h.n_runs + 1) * h.incidence_freq)) == h.total_incidences
    assert int(h.pattern_counts.sum()) == d
    assert h.run_sizes.tolist() == [len(set(r)) for r in runs]


def _three_runs() -> CaptureHistory:
    matrix = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]])
    return CaptureHistory.from_matrix(matrix, run_ids=["a", "b", "c"], costs=[1.0, 2.0, 3.0])


def test_a_run_cannot_enter_a_pool_twice_through_a_negative_position() -> None:
    history = _three_runs()
    # -3 is run "a" again: pooling it with position 0 would count its entities twice.
    with pytest.raises(ValueError, match="at most one pool"):
        history.pool([[0, -3], [1]])
    with pytest.raises(ValueError, match="at most one pool"):
        history.pool([[0], [1, -3]])
    with pytest.raises(ValueError, match="must not repeat"):
        history.select_runs([0, -3])
    # A negative position counts from the end, as everywhere in Python.
    last = history.select_runs([-1])
    assert last.run_ids == ("c",)
    assert last.costs == (3.0,)
    assert np.array_equal(last.counts, history.select_runs([2]).counts)
    pooled = history.pool([[0, -1], [1]])
    assert pooled.run_ids == ("a+c", "b")
    assert pooled.costs == (4.0, 2.0)
    assert np.array_equal(pooled.counts, history.pool([[0, 2], [1]]).counts)
    assert pooled.counts.sum() == history.counts.sum()


def test_run_positions_are_checked() -> None:
    history = _three_runs()
    for bad in (3, -4, 17):
        with pytest.raises(IndexError, match="out of range for a history of 3 runs"):
            history.select_runs([bad])
        with pytest.raises(IndexError, match="out of range for a history of 3 runs"):
            history.pool([[0], [bad]])
    # A fractional position is not rounded, a truth value is not a position.
    for bad in (1.7, 1.0, "1", None):
        with pytest.raises(TypeError):
            history.select_runs([bad])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            history.pool([[0], [bad]])  # type: ignore[list-item]
    for bad_flag in (True, np.True_):
        with pytest.raises(TypeError, match="not a boolean"):
            history.select_runs([bad_flag])
        with pytest.raises(TypeError, match="not a boolean"):
            history.pool([[bad_flag]])
        with pytest.raises(TypeError, match="not a boolean"):
            history.prefix(bad_flag)
    with pytest.raises(TypeError):
        history.prefix(2.0)  # type: ignore[arg-type]
    # numpy integers are positions like any other integer.
    assert history.select_runs([np.int64(1), np.int32(0)]).run_ids == ("b", "a")
    assert history.prefix(np.int64(2)).run_ids == ("a", "b")
    assert history.pool([np.array([0, 1]), np.array([2])]).run_ids == ("a+b", "c")


def test_a_pool_needs_at_least_one_run() -> None:
    history = _three_runs()
    with pytest.raises(ValueError, match="every pool needs at least one run"):
        history.pool([[], [1]])
    # No pools at all is the history before any run, like prefix(0).
    empty = history.pool([])
    assert (empty.n_runs, empty.n_observed) == (0, 0)
    assert history.prefix(0).n_runs == 0
    assert history.select_runs([]).n_observed == 0


@given(st.integers(min_value=1, max_value=6), st.data())
@settings(max_examples=60, deadline=None)
def test_selection_and_pooling_agree_with_the_matrix(k: int, data: st.DataObject) -> None:
    rows = data.draw(
        st.lists(
            st.lists(st.integers(0, 3), min_size=k, max_size=k).filter(lambda r: sum(r) > 0),
            min_size=1,
            max_size=25,
        )
    )
    matrix = np.array(rows, dtype=np.int64)
    history = CaptureHistory.from_matrix(matrix)
    order = data.draw(st.permutations(range(k)))
    size = data.draw(st.integers(0, k))
    chosen = [t if data.draw(st.booleans()) else t - k for t in order[:size]]
    picked = history.select_runs(chosen)
    columns = [t % k for t in chosen]
    expected = matrix[:, columns] if columns else matrix[:, :0]
    expected = expected[expected.sum(axis=1) > 0]
    assert np.array_equal(picked.counts, expected)
    assert picked.run_ids == tuple(history.run_ids[t] for t in columns)
    # Every partition of the runs into pools keeps every detection.
    cut = data.draw(st.integers(0, k))
    groups = [g for g in (list(order[:cut]), list(order[cut:])) if g]
    pooled = history.pool(groups)
    assert pooled.counts.sum() == matrix.sum()
    assert pooled.n_observed == history.n_observed
    for column, group in enumerate(groups):
        assert np.array_equal(pooled.counts[:, column], matrix[:, group].sum(axis=1))


def test_unsigned_count_matrices_are_accepted() -> None:
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64, np.int8, np.int32):
        history = CaptureHistory.from_matrix(np.array([[3, 1], [0, 2], [0, 0]], dtype=dtype))
        assert history.counts.dtype == np.int64
        assert history.counts.tolist() == [[3, 1], [0, 2]]
    # Counts that do not fit are refused, whatever the type.
    for dtype, value in ((np.uint64, 2**63 + 5), (np.uint64, 2**62), (np.int64, 2**62)):
        with pytest.raises(ValueError, match="counts are too large"):
            CaptureHistory.from_matrix(np.array([[value, 1]], dtype=dtype))
    big = CaptureHistory.from_matrix(np.array([[2**61, 1]], dtype=np.uint64))
    assert big.counts.tolist() == [[2**61, 1]]
    assert CaptureHistory.from_matrix(np.zeros((0, 2), dtype=np.uint64)).n_observed == 0


def test_costs_are_finite_non_negative_numbers() -> None:
    matrix = np.array([[1, 0], [1, 1]])
    for bad in ([1.0, math.inf], [1.0, -math.inf], [1.0, math.nan], [1.0, -0.5]):
        with pytest.raises(ValueError, match="costs must be finite non-negative numbers"):
            CaptureHistory.from_matrix(matrix, costs=bad)
    for wrong in (["1", "2"], [1.0, None], [True, False], [1.0, [2.0]]):
        with pytest.raises(TypeError, match="costs must be numbers"):
            CaptureHistory.from_matrix(matrix, costs=wrong)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one value per run"):
        CaptureHistory.from_matrix(matrix, costs=[1.0])
    good = CaptureHistory.from_matrix(matrix, costs=[np.float32(1.5), np.int64(2)])
    assert good.costs == (1.5, 2.0)
    assert all(type(cost) is float for cost in good.costs)
    zero = CaptureHistory.from_matrix(matrix, costs=[0, -0.0])
    assert zero.costs == (0.0, 0.0)
    assert all(math.copysign(1.0, cost) == 1.0 for cost in zero.costs)
    assert CaptureHistory.from_runs([["a"], ["a", "b"]], costs=[2, 3]).costs == (2.0, 3.0)


def test_pooling_runs_whose_ids_are_not_strings() -> None:
    matrix = np.array([[1, 0, 1], [1, 1, 0]])
    history = CaptureHistory.from_matrix(matrix, run_ids=[1, 2, 3])  # type: ignore[list-item]
    assert history.pool([[0, 1], [2]]).run_ids == ("1+2", "3")
