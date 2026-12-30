"""Tests for the input layer: layouts, validation, adapters and the writer."""

from __future__ import annotations

import http.client
import io as stdlib_io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass.core import MissingMassError
from missing_mass.io import (
    FINDALL_STATUSES,
    InputError,
    Issue,
    LoadResult,
    fetch_findall_result,
    load_runs,
    runs_from_findall,
    runs_from_keys,
    write_run_files,
    write_runs,
)
from missing_mass.records import Record, Run

FIXTURES = Path(__file__).parent / "fixtures"
PER_RUN = [FIXTURES / "per_run" / f"run{i}.jsonl" for i in (1, 2, 3)]
FINDALL = [FIXTURES / f"findall_run_{letter}.json" for letter in "abc"]


def write_lines(path: Path, lines: list[Any]) -> Path:
    text = "".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Layouts
# --------------------------------------------------------------------------- #


def test_per_run_layout_fixture() -> None:
    result = load_runs(PER_RUN)
    assert isinstance(result, LoadResult)
    assert [run.run_id for run in result.runs] == ["run1", "run2", "run3"]
    assert result.issues == ()
    assert result.n_skipped == 0
    assert result.n_records == 7

    run1, run2, run3 = result.runs
    assert run1.cost == 1.5
    assert run1.records == (
        Record(
            id="c-001",
            name="Northwind Robotics",
            url="https://northwind-robotics.example",
            location="Austin, TX",
        ),
        Record(name="Bluebird Logistics", url="bluebird-logistics.example", count=3),
        Record(name="Cedar Analytics", url="cedar-analytics.example"),
        Record(id="42", name="Harbor Foods"),
    )
    assert run2.cost == 2.0
    assert isinstance(run2.cost, float)
    assert [record.name for record in run2.records] == [
        "Northwind Robotics Inc.",
        "Cedar Analytics",
        "Juniper Books",
    ]
    assert run2.records[1].count == 2
    assert run3 == Run(run_id="run3", records=(), cost=None)


def test_per_run_order_follows_argument_order() -> None:
    result = load_runs([PER_RUN[1], PER_RUN[2], PER_RUN[0]])
    assert [run.run_id for run in result.runs] == ["run2", "run3", "run1"]


def test_long_layout_fixture() -> None:
    result = load_runs([FIXTURES / "long.jsonl"])
    assert [run.run_id for run in result.runs] == ["alpha", "beta", "gamma", "4"]
    assert result.issues == ()
    alpha, beta, gamma, four = result.runs
    assert alpha.cost == 0.75
    assert [record.name for record in alpha.records] == ["Northwind Robotics", "Cedar Analytics"]
    assert alpha.records[1].count == 2
    assert beta.cost == 1.25
    assert len(beta.records) == 2
    assert gamma == Run(run_id="gamma", records=(), cost=0.5)
    assert four.records == (Record(id="c-009", name="Juniper Books"),)
    assert four.cost is None
    assert result.n_records == 5


def test_long_layout_over_several_files_is_concatenated(tmp_path: Path) -> None:
    first = write_lines(tmp_path / "part1.jsonl", [{"run": "b", "name": "Harbor Foods"}])
    second = write_lines(
        tmp_path / "part2.jsonl",
        [{"run": "a", "name": "Juniper Books"}, {"run": "b", "name": "Cedar Analytics"}],
    )
    result = load_runs([first, second])
    assert [run.run_id for run in result.runs] == ["b", "a"]
    assert [record.name for record in result.runs[0].records] == ["Harbor Foods", "Cedar Analytics"]


def test_auto_detection_per_file_and_explicit_layouts(tmp_path: Path) -> None:
    mixed_inputs = load_runs([PER_RUN[0], FIXTURES / "long.jsonl"])
    assert [run.run_id for run in mixed_inputs.runs] == ["run1", "alpha", "beta", "gamma", "4"]

    # Explicit per-run: "run" is just an unknown field and the stem is the id.
    forced = load_runs([FIXTURES / "long.jsonl"], layout="per-run")
    assert [run.run_id for run in forced.runs] == ["long"]
    assert forced.runs[0].cost == 0.75
    assert len(forced.issues) == 2  # the two later, different run_cost values
    assert forced.n_skipped == 0

    # Explicit long: records without "run" are skipped and reported.
    path = write_lines(tmp_path / "x.jsonl", [{"name": "Harbor Foods"}, {"run": "r", "name": "A"}])
    forced_long = load_runs([path], layout="long")
    assert [run.run_id for run in forced_long.runs] == ["r"]
    assert forced_long.n_skipped == 1
    assert forced_long.issues[0].line == 1
    assert "run" in forced_long.issues[0].message


def test_mixed_layout_inside_one_file_is_an_error(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "mixed.jsonl",
        [{"run": "a", "name": "Harbor Foods"}, {"name": "Juniper Books"}],
    )
    with pytest.raises(InputError, match=r"mixed\.jsonl:2: .*mixes layouts"):
        load_runs([path])
    path = write_lines(
        tmp_path / "mixed2.jsonl",
        [{"name": "Juniper Books"}, {}, {"run": "a", "name": "Harbor Foods"}],
    )
    with pytest.raises(InputError, match=r"mixed2\.jsonl:3: "):
        load_runs([path])


def test_empty_inputs(tmp_path: Path) -> None:
    assert load_runs([]) == LoadResult(runs=(), issues=(), n_records=0, n_skipped=0)

    empty = tmp_path / "quiet.jsonl"
    empty.write_text("", encoding="utf-8")
    blank = tmp_path / "blank.jsonl"
    blank.write_text("\n   \n\r\n", encoding="utf-8")
    result = load_runs([empty, blank])
    assert result.runs == (Run(run_id="quiet"), Run(run_id="blank"))
    assert result.issues == ()

    # In the long layout a file without records declares nothing.
    assert load_runs([empty], layout="long").runs == ()


def test_single_path_and_pathlike_are_accepted() -> None:
    as_str = load_runs(str(FIXTURES / "long.jsonl"))
    as_path = load_runs(FIXTURES / "long.jsonl")  # type: ignore[arg-type]
    assert as_str == as_path
    assert len(as_str.runs) == 4


def test_unusable_input_raises_input_error(tmp_path: Path) -> None:
    assert issubclass(InputError, MissingMassError)
    with pytest.raises(InputError, match="not found"):
        load_runs([tmp_path / "absent.jsonl"])
    with pytest.raises(InputError, match="directory"):
        load_runs([tmp_path])
    with pytest.raises(InputError, match="layout"):
        load_runs([], layout="wide")
    with pytest.raises(InputError, match="adapter"):
        load_runs([], adapter="csv")
    with pytest.raises(InputError, match="paths"):
        load_runs([3])  # type: ignore[list-item]

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = write_lines(tmp_path / "a" / "run.jsonl", [{"name": "Harbor Foods"}])
    two = write_lines(tmp_path / "b" / "run.jsonl", [{"name": "Juniper Books"}])
    with pytest.raises(InputError, match="duplicate run id 'run'"):
        load_runs([one, two])


# --------------------------------------------------------------------------- #
# Malformed input
# --------------------------------------------------------------------------- #


def test_malformed_lines_are_reported_with_line_numbers() -> None:
    path = FIXTURES / "malformed.jsonl"
    result = load_runs([path])
    assert [run.run_id for run in result.runs] == ["malformed"]
    run = result.runs[0]
    assert run.records == (
        Record(name="Northwind Robotics", url="northwind-robotics.example"),
        Record(name="Juniper Books"),
        Record(name="Maple Street Cafe", count=2),
    )
    assert run.cost == 1.0  # first value wins
    assert result.n_records == 3
    assert result.n_skipped == 8
    assert all(isinstance(issue, Issue) and issue.path == str(path) for issue in result.issues)

    by_line = {issue.line: issue.message for issue in result.issues}
    assert sorted(by_line) == [2, 3, 4, 5, 6, 7, 9, 10, 12]
    assert "invalid JSON" in by_line[2]
    assert "expected a JSON object, got array" in by_line[3]
    assert "no usable identifier" in by_line[4]
    assert "bad count" in by_line[5]
    assert "bad count" in by_line[6]
    assert "bad run_cost" in by_line[7]
    assert "conflicting" in by_line[9]
    assert "no usable identifier" in by_line[10]
    assert "got number" in by_line[12]


def test_strict_mode_raises_on_first_problem(tmp_path: Path) -> None:
    path = FIXTURES / "malformed.jsonl"
    with pytest.raises(InputError) as excinfo:
        load_runs([path], strict=True)
    assert str(excinfo.value).startswith(f"{path}:2: invalid JSON")

    # A cost conflict drops nothing but is still a problem in strict mode.
    conflict = write_lines(
        tmp_path / "c.jsonl", [{"name": "A", "run_cost": 1}, {"name": "B", "run_cost": 2}]
    )
    with pytest.raises(InputError, match=r"c\.jsonl:2: conflicting"):
        load_runs([conflict], strict=True)

    # Clean input is unaffected.
    assert load_runs(PER_RUN, strict=True) == load_runs(PER_RUN)


def test_bytes_level_damage_is_contained(tmp_path: Path) -> None:
    path = tmp_path / "damaged.jsonl"
    path.write_bytes(
        b'\xef\xbb\xbf{"name": "Harbor Foods"}\r\n'
        b'{"name": "\xff\xfe"}\n'
        b'{"name": "Caf\xc3\xa9 Juniper"}\n'
        b'{"name": NaN}\n' + b"[" * 5000 + b"\n"
        b'{"name": "Last Line Without Newline"}'
    )
    result = load_runs([path])
    assert [record.name for record in result.runs[0].records] == [
        "Harbor Foods",
        "Caf\u00e9 Juniper",
        "Last Line Without Newline",
    ]
    assert [issue.line for issue in result.issues] == [2, 4, 5]
    assert "UTF-8" in result.issues[0].message
    assert result.n_skipped == 3


@pytest.mark.parametrize(
    "count",
    [0, -1, 1.5, "2", True, [1], {"n": 1}, float("inf"), float("nan"), 1e400],
)
def test_bad_counts_are_skipped(tmp_path: Path, count: Any) -> None:
    path = write_lines(tmp_path / "r.jsonl", [{"name": "Harbor Foods", "count": count}])
    result = load_runs([path])
    assert result.runs == (Run(run_id="r"),)
    assert result.n_skipped == 1
    assert "bad count" in result.issues[0].message


def test_good_counts(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "r.jsonl",
        [
            {"name": "A", "count": 1},
            {"name": "B", "count": 7.0},
            {"name": "C", "count": None},
            {"name": "D"},
            {"name": "E", "count": 2**63 - 1},
        ],
    )
    result = load_runs([path])
    assert [record.count for record in result.runs[0].records] == [1, 7, 1, 1, 2**63 - 1]
    assert result.issues == ()


@pytest.mark.parametrize("count", [2**63, 10**30, 1e308])
def test_counts_beyond_64_bits_are_skipped(tmp_path: Path, count: Any) -> None:
    # Counts end up in 64-bit integer arrays downstream; a larger value is
    # reported here instead of overflowing there.
    path = write_lines(tmp_path / "r.jsonl", [{"name": "A", "count": count}, {"name": "B"}])
    result = load_runs([path])
    assert [record.name for record in result.runs[0].records] == ["B"]
    assert result.n_skipped == 1
    assert result.issues[0].line == 1
    assert "2**63 - 1" in result.issues[0].message
    with pytest.raises(InputError, match="count"):
        write_runs([Run("a", (Record(name="A", count=10**30),))], tmp_path / "out.jsonl")
    assert not (tmp_path / "out.jsonl").exists()


@pytest.mark.parametrize("cost", [-0.5, "3", True, [1], float("inf"), float("nan"), 10**400])
def test_bad_costs_are_skipped(tmp_path: Path, cost: Any) -> None:
    path = write_lines(
        tmp_path / "r.jsonl",
        [{"run": "a", "run_cost": cost}, {"run": "a", "name": "Harbor Foods", "run_cost": cost}],
    )
    result = load_runs([path])
    assert result.runs == ()
    assert result.n_skipped == 2
    assert all("bad run_cost" in issue.message for issue in result.issues)


def test_cost_semantics(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "costs.jsonl",
        [
            {"run": "a", "name": "A", "run_cost": 2},
            {"run": "a", "name": "B", "run_cost": 2.0},  # same value: no conflict
            {"run": "a", "name": "C", "run_cost": None},  # null: nothing stated
            {"run": "b", "name": "A"},
            {"run": "b", "run_cost": 0},  # zero is a legitimate cost
            {"run": "c", "run_cost": None},  # declares an empty run of unknown cost
            {"run": "a", "run_cost": 5},  # conflict: first value wins
        ],
    )
    result = load_runs([path])
    assert [(run.run_id, run.cost, len(run.records)) for run in result.runs] == [
        ("a", 2.0, 3),
        ("b", 0.0, 1),
        ("c", None, 0),
    ]
    assert [issue.line for issue in result.issues] == [7]
    assert result.n_skipped == 0


def test_malformed_field_types_are_skipped(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "r.jsonl",
        [
            {"name": 17},
            {"id": 1.5},
            {"id": True},
            {"name": "Harbor Foods", "url": ["harbor-foods.example"]},
            {"name": "Harbor Foods", "location": {"city": "Austin"}},
            {"run_cost": 1, "location": "Austin"},
            {"id": "  ", "name": "", "url": None, "domain": " "},
            {"id": 0},
            {"id": " c-7 ", "name": " Harbor Foods ", "url": " harbor-foods.example "},
        ],
    )
    result = load_runs([path])
    assert result.runs[0].records == (
        Record(id="0"),
        Record(id="c-7", name="Harbor Foods", url="harbor-foods.example"),
    )
    assert [issue.line for issue in result.issues] == [1, 2, 3, 4, 5, 6, 7]
    assert result.n_skipped == 7


def test_url_takes_precedence_over_domain(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "r.jsonl",
        [
            {"url": "https://harbor-foods.example/menu", "domain": "harbor-foods.example"},
            {"url": "", "domain": "juniper-books.example"},
        ],
    )
    records = load_runs([path]).runs[0].records
    assert [record.url for record in records] == [
        "https://harbor-foods.example/menu",
        "juniper-books.example",
    ]


def test_field_map(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "export.jsonl",
        [
            {"pass": 1, "spend": 3.5},
            {"pass": 1, "company_name": "Harbor Foods", "website": "harbor-foods.example"},
            {"pass": 1, "crunch_id": "x-9", "hq": "Austin, TX", "hits": 4, "name": "ignored"},
            {"pass": 2, "company_name": "Juniper Books", "id": "ignored", "run": "ignored"},
        ],
    )
    field_map = {
        "name": "company_name",
        "url": "website",
        "id": "crunch_id",
        "run": "pass",
        "run_cost": "spend",
        "location": "hq",
        "count": "hits",
    }
    result = load_runs([path], field_map=field_map)
    assert result.issues == ()
    assert result.runs == (
        Run(
            run_id="1",
            records=(
                Record(name="Harbor Foods", url="harbor-foods.example"),
                Record(id="x-9", location="Austin, TX", count=4),
            ),
            cost=3.5,
        ),
        Run(run_id="2", records=(Record(name="Juniper Books"),), cost=None),
    )

    # Issues use the mapped names so that they point at the caller's fields.
    bad = write_lines(tmp_path / "bad.jsonl", [{"pass": 1, "company_name": "A", "hits": 0}])
    assert "bad hits" in load_runs([bad], field_map=field_map).issues[0].message

    with pytest.raises(InputError, match="unknown field_map key 'title'"):
        load_runs([path], field_map={"title": "company_name"})
    with pytest.raises(InputError, match="non-empty string"):
        load_runs([path], field_map={"name": ""})
    with pytest.raises(InputError, match="generic adapter"):
        load_runs(FINDALL, adapter="findall", field_map={"name": "title"})


def test_large_file_is_streamed(tmp_path: Path) -> None:
    n_lines = 200_000
    path = tmp_path / "big.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for index in range(n_lines):
            if index % 50_000 == 49_999:
                handle.write("{broken\n")
            else:
                handle.write(f'{{"run": "r{index % 4}", "id": "e{index % 30_000}"}}\n')
    result = load_runs([path])
    assert [run.run_id for run in result.runs] == ["r0", "r1", "r2", "r3"]
    assert result.n_skipped == 4
    assert result.n_records == n_lines - 4
    assert [issue.line for issue in result.issues] == [50_000, 100_000, 150_000, 200_000]


# --------------------------------------------------------------------------- #
# write_runs and runs_from_keys
# --------------------------------------------------------------------------- #


def test_write_runs_round_trip(tmp_path: Path) -> None:
    runs = (
        Run(
            run_id="first",
            records=(
                Record(id="c-1", name="Harbor Foods", url="harbor-foods.example", count=3),
                Record(name="Caf\u00e9 Juniper", location="Lyon"),
                Record(name="Harbor Foods"),
                Record(name="Harbor Foods"),
            ),
            cost=1.25,
        ),
        Run(run_id="empty-known-cost", cost=0.0),
        Run(run_id="empty-unknown-cost"),
        Run(run_id="no cost", records=(Record(url="juniper-books.example"),)),
    )
    path = tmp_path / "out.jsonl"
    write_runs(runs, path)
    result = load_runs([path])
    assert result.runs == runs
    assert result.issues == ()

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"run": "first", "run_cost": 1.25}
    assert lines[1] == {
        "run": "first",
        "id": "c-1",
        "name": "Harbor Foods",
        "url": "harbor-foods.example",
        "count": 3,
    }
    assert {"run": "empty-unknown-cost", "run_cost": None} in lines
    assert "Caf\u00e9" in path.read_text(encoding="utf-8")

    # Fixtures survive a load -> write -> load cycle unchanged.
    for source in ([FIXTURES / "long.jsonl"], PER_RUN):
        loaded = load_runs(source).runs
        write_runs(loaded, path)
        assert load_runs([path]).runs == loaded

    write_runs((), path)
    assert path.read_text(encoding="utf-8") == ""
    assert load_runs([path], layout="long").runs == ()


def test_write_runs_rejects_unrepresentable_runs(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    bad_inputs: list[tuple[Run, ...]] = [
        (Run(run_id="a"), Run(run_id="a")),
        (Run(run_id=""),),
        (Run(run_id=" a"),),
        (Run(run_id="a", records=(Record(),)),),
        (Run(run_id="a", records=(Record(location="Austin"),)),),
        (Run(run_id="a", records=(Record(name="A", count=0),)),),
        (Run(run_id="a", cost=-1.0),),
        (Run(run_id="a", cost=float("nan")),),
        (Run(run_id="a", records=(Record(name="unpaired \ud800 surrogate"),)),),
        (Run(run_id="a", records=(Record(name="A", count=10**5000),)),),
    ]
    for runs in bad_inputs:
        with pytest.raises(InputError):
            write_runs(runs, path)
        assert not path.exists()
    with pytest.raises(InputError, match="cannot be written"):
        write_runs((Run(run_id="a"),), tmp_path / "missing-dir" / "out.jsonl")


_text = st.text(alphabet=st.characters(exclude_categories=["Cs"]), min_size=1, max_size=12).filter(
    lambda value: value == value.strip()
)
_records = st.builds(
    Record,
    id=st.none() | _text,
    name=st.none() | _text,
    url=st.none() | _text,
    location=st.none() | _text,
    count=st.integers(min_value=1, max_value=10**12),
).filter(lambda record: not (record.id is None and record.name is None and record.url is None))
_costs = st.none() | st.floats(min_value=0.0, max_value=1e12, allow_nan=False)
_runs = st.lists(
    st.tuples(_text, st.lists(_records, max_size=5), _costs),
    max_size=5,
    unique_by=lambda item: item[0],
).map(
    lambda items: tuple(
        Run(run_id=run_id, records=tuple(records), cost=cost) for run_id, records, cost in items
    )
)


@settings(max_examples=60, deadline=None)
@given(runs=_runs)
def test_write_runs_round_trip_property(
    tmp_path_factory: pytest.TempPathFactory, runs: Any
) -> None:
    path = tmp_path_factory.mktemp("roundtrip") / "runs.jsonl"
    write_runs(runs, path)
    result = load_runs([path], layout="long")
    assert result.runs == runs
    assert result.issues == ()


_json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=8),
    lambda children: (
        st.lists(children, max_size=3)
        | st.dictionaries(
            st.sampled_from(
                ["id", "name", "url", "domain", "location", "count", "run", "run_cost"]
            ),
            children,
            max_size=5,
        )
    ),
    max_leaves=8,
)


@settings(max_examples=150, deadline=None)
@given(values=st.lists(_json_values, max_size=8), layout=st.sampled_from(["per-run", "long"]))
def test_arbitrary_json_never_escapes_as_a_raw_error(
    tmp_path_factory: pytest.TempPathFactory, values: list[Any], layout: str
) -> None:
    path = tmp_path_factory.mktemp("fuzz") / "input.jsonl"
    write_lines(path, values)
    result = load_runs([path], layout=layout)
    assert result.n_records == sum(len(run.records) for run in result.runs)
    # A generated string is written verbatim and may itself contain line
    # feeds, so the bound is the number of physical lines, not of values.
    n_lines = path.read_bytes().count(b"\n")
    assert result.n_skipped <= n_lines
    assert all(1 <= issue.line <= n_lines for issue in result.issues)
    for run in result.runs:
        assert run.cost is None or run.cost >= 0.0
        for record in run.records:
            assert record.count >= 1
            assert record.id or record.name or record.url
    try:
        load_runs([path])
        load_runs([path], strict=True)
    except InputError:
        pass
    # A result object of the wrong shape is reported, never raised.
    runs, _ = runs_from_findall(values)
    assert len(runs) <= len(values)


@settings(max_examples=100, deadline=None)
@given(data=st.binary(max_size=200))
def test_arbitrary_bytes_never_escape_as_a_raw_error(
    tmp_path_factory: pytest.TempPathFactory, data: bytes
) -> None:
    path = tmp_path_factory.mktemp("fuzz") / "input.jsonl"
    path.write_bytes(data)
    for adapter in ("generic", "findall"):
        try:
            result = load_runs([path], adapter=adapter)
        except InputError:
            continue
        assert result.n_records == sum(len(run.records) for run in result.runs)


def test_runs_from_keys() -> None:
    runs = runs_from_keys([["a", "b", "a"], [], ("b", "c"), iter(["d"])])
    assert runs == (
        Run(run_id="run1", records=(Record(id="a", count=2), Record(id="b"))),
        Run(run_id="run2"),
        Run(run_id="run3", records=(Record(id="b"), Record(id="c"))),
        Run(run_id="run4", records=(Record(id="d"),)),
    )
    named = runs_from_keys([["a"], ["b"]], run_ids=["mon", "tue"], costs=[1, None])
    assert [(run.run_id, run.cost) for run in named] == [("mon", 1.0), ("tue", None)]
    assert runs_from_keys([]) == ()
    assert runs_from_keys([[1, 2]])[0].records == (  # type: ignore[list-item]
        Record(id="1"),
        Record(id="2"),
    )


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("abc",), {}),
        ((["abc"],), {}),
        (([["a"], ["b"]],), {"run_ids": ["x"]}),
        (([["a"], ["b"]],), {"run_ids": ["x", "x"]}),
        (([["a"]],), {"run_ids": [""]}),
        (([["a"]],), {"costs": [1.0, 2.0]}),
        (([["a"]],), {"costs": [-1.0]}),
        (([["a"]],), {"costs": [float("nan")]}),
        (([[""]],), {}),
        (([[None]],), {}),
        (([[1.5]],), {}),
        (([5],), {}),
    ],
)
def test_runs_from_keys_rejects_bad_input(args: Any, kwargs: Any) -> None:
    with pytest.raises(InputError):
        runs_from_keys(*args, **kwargs)


# --------------------------------------------------------------------------- #
# FindAll adapter
# --------------------------------------------------------------------------- #


def load_documents() -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in FINDALL]


def test_findall_fixtures_have_the_documented_shape() -> None:
    for document in load_documents():
        assert {"run", "candidates"} <= set(document)
        metrics = document["run"]["status"]["metrics"]
        candidates = document["candidates"]
        assert metrics["generated_candidates_count"] == len(candidates)
        assert metrics["matched_candidates_count"] == sum(
            candidate["match_status"] == "matched" for candidate in candidates
        )
        for candidate in candidates:
            assert candidate["match_status"] in FINDALL_STATUSES
            assert candidate["candidate_id"].startswith("candidate_")
            host = candidate["url"].split("//")[-1].split("/")[0]
            assert host.endswith(".example")


def test_findall_adapter_on_fixtures() -> None:
    result = load_runs(FINDALL, adapter="findall")
    assert result.issues == ()
    assert result.n_skipped == 0
    assert [run.run_id for run in result.runs] == [
        "findall_a1b2c3d4e5f60001",
        "findall_a1b2c3d4e5f60002",
        "findall_a1b2c3d4e5f60003",
    ]
    assert [len(run.records) for run in result.runs] == [4, 3, 5]
    assert result.n_records == 12
    # Cost comes from run.metadata["cost"] when present.
    assert [run.cost for run in result.runs] == [2.5, 3.0, None]

    run_a = result.runs[0]
    assert run_a.records == (
        Record(name="Northwind Robotics", url="northwind-robotics.example"),
        Record(name="Bluebird Automation", url="https://www.bluebird-automation.example"),
        Record(name="Cedar Machines", url="cedar-machines.example"),
        Record(name="Harbor Mechatronics", url="https://harbor-mechatronics.example/"),
    )
    # candidate_id is unique to a run and must not leak into Record.id.
    assert all(record.id is None for run in result.runs for record in run.records)
    # Bare hosts are passed through unchanged for entity resolution.
    assert result.runs[1].records[1].url == "www.cedar-machines.example"

    in_memory, issues = runs_from_findall(load_documents())
    assert in_memory == result.runs
    assert issues == ()


def test_findall_status_filter() -> None:
    documents = load_documents()
    everything, _ = runs_from_findall(documents, include_statuses=FINDALL_STATUSES)
    assert [len(run.records) for run in everything] == [6, 5, 7]

    rejected, _ = runs_from_findall(documents, include_statuses=("unmatched", "discarded"))
    assert [[record.name for record in run.records] for run in rejected] == [
        ["Juniper Software", "Kestrel Holdings"],
        ["Juniper Software"],
        ["Kestrel Holdings", "Pinecrest Tooling"],
    ]

    via_files = load_runs(FINDALL, adapter="findall", include_statuses=["generated"])
    assert [len(run.records) for run in via_files.runs] == [0, 1, 0]
    # A bare string is one status, not a sequence of characters.
    assert (
        runs_from_findall(documents, include_statuses="matched")[0]
        == runs_from_findall(documents)[0]
    )
    assert all(
        len(run.records) == 0 for run in runs_from_findall(documents, include_statuses=())[0]
    )

    with pytest.raises(InputError, match="unknown match status 'accepted'"):
        runs_from_findall(documents, include_statuses=("matched", "accepted"))
    with pytest.raises(InputError, match="unknown match status"):
        load_runs(FINDALL, adapter="findall", include_statuses=("everything",))


def test_findall_costs_argument_takes_precedence() -> None:
    documents = load_documents()
    costs = {"findall_a1b2c3d4e5f60001": 9, "findall_a1b2c3d4e5f60003": 0.25, "other": 1.0}
    runs, issues = runs_from_findall(documents, costs=costs)
    assert [run.cost for run in runs] == [9.0, 3.0, 0.25]
    assert issues == ()

    runs, issues = runs_from_findall(documents, costs={"findall_a1b2c3d4e5f60001": -1.0})
    assert runs[0].cost is None
    assert len(issues) == 1
    assert "cost" in issues[0].message

    documents[1]["run"]["metadata"] = {"cost": "three"}
    runs, issues = runs_from_findall(documents)
    assert runs[1].cost is None
    assert issues[0].path == "results[1]"
    assert issues[0].line == 0


def test_findall_jsonl_and_array_documents(tmp_path: Path) -> None:
    documents = load_documents()
    expected = load_runs(FINDALL, adapter="findall").runs

    jsonl = tmp_path / "results.jsonl"
    jsonl.write_text(
        "\n".join(["", *(json.dumps(document) for document in documents), ""]), encoding="utf-8"
    )
    assert load_runs([jsonl], adapter="findall").runs == expected

    # Unicode line separators inside strings must not split a JSON Lines record.
    separators = tmp_path / "separators.jsonl"
    with_separator = json.loads(json.dumps(documents[0]))
    with_separator["candidates"][0]["description"] = "first\u2028second\x85third"
    separators.write_text(
        json.dumps(with_separator, ensure_ascii=False)
        + "\n"
        + json.dumps(documents[1], ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    separated = load_runs([separators], adapter="findall")
    assert separated.runs == expected[:2]
    assert separated.issues == ()

    array = tmp_path / "results.json"
    array.write_text(json.dumps(documents), encoding="utf-8")
    assert load_runs([array], adapter="findall").runs == expected

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert load_runs([empty], adapter="findall").runs == ()

    broken = tmp_path / "broken.jsonl"
    broken.write_text(
        json.dumps(documents[0]) + "\n{not json\n" + json.dumps(documents[2]) + "\n[1]\n",
        encoding="utf-8",
    )
    result = load_runs([broken], adapter="findall")
    assert [run.run_id for run in result.runs] == [expected[0].run_id, expected[2].run_id]
    assert [(issue.line, issue.path) for issue in result.issues] == [
        (2, str(broken)),
        (4, str(broken)),
    ]
    assert result.n_skipped == 2
    with pytest.raises(InputError, match=r"broken\.jsonl:2: invalid JSON"):
        load_runs([broken], adapter="findall", strict=True)
    with pytest.raises(InputError, match="not found"):
        load_runs([tmp_path / "absent.json"], adapter="findall")


def test_findall_degenerate_results() -> None:
    results: list[Any] = [
        {"candidates": []},  # no run object: fallback id
        {"run": {"findall_id": "findall_x"}, "candidates": []},
        {"run": {"findall_id": "findall_x"}, "candidates": []},  # duplicate id
        {"run": {"findall_id": "findall_y"}},  # no candidates: not a result
        "not an object",
        {
            "run": {"findall_id": "findall_z", "status": {"is_active": True}, "metadata": None},
            "candidates": [
                {"name": "Harbor Foods", "url": "harbor-foods.example", "match_status": "matched"},
                {"name": "", "url": None, "match_status": "matched"},
                {"name": "Juniper Books", "match_status": "pending"},
                {"name": 12, "match_status": "matched"},
                "candidate",
                {"name": "Cedar Analytics", "match_status": "matched"},
                {"url": "maple-drives.example", "match_status": "matched"},
                {"name": "Harbor Foods", "url": "harbor-foods.example", "match_status": "matched"},
            ],
        },
    ]
    runs, issues = runs_from_findall(results)
    assert [run.run_id for run in runs] == ["run1", "findall_x", "findall_x#2", "findall_z"]
    assert runs[3].records == (
        Record(name="Harbor Foods", url="harbor-foods.example"),
        Record(name="Cedar Analytics"),
        Record(url="maple-drives.example"),
        Record(name="Harbor Foods", url="harbor-foods.example"),
    )
    messages = [(issue.path, issue.message) for issue in issues]
    assert [path for path, _ in messages] == [
        "results[0]",
        "results[2]",
        "results[3]",
        "results[4]",
        *["results[5]"] * 5,
    ]
    assert "findall_id" in messages[0][1]
    assert "duplicate run id" in messages[1][1]
    assert "candidates" in messages[2][1]
    assert "still active" in messages[4][1]
    assert "candidates[1]" in messages[5][1]
    assert "candidates[2]" in messages[6][1]
    assert runs_from_findall([]) == ((), ())


# --------------------------------------------------------------------------- #
# Live adapter (never touches the network)
# --------------------------------------------------------------------------- #


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


class FakeUrlopen:
    def __init__(self, body: bytes = b"{}", error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.calls: list[tuple[urllib.request.Request, float]] = []

    def __call__(self, request: urllib.request.Request, timeout: float = 0.0) -> FakeResponse:
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return FakeResponse(self.body)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("PARALLEL_API_KEY", "MISSING_MASS_FINDALL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_fetch_findall_result_with_monkeypatched_urlopen(clean_env: pytest.MonkeyPatch) -> None:
    body = FINDALL[0].read_bytes()
    fake = FakeUrlopen(body)
    clean_env.setattr(urllib.request, "urlopen", fake)
    clean_env.setenv("PARALLEL_API_KEY", "key-from-environment")

    document = fetch_findall_result("findall_a1b2c3d4e5f60001", timeout=5)
    assert document == json.loads(body)
    request, timeout = fake.calls[0]
    assert request.full_url == (
        "https://api.parallel.ai/v1beta/findall/runs/findall_a1b2c3d4e5f60001/result"
    )
    assert request.get_method() == "GET"
    assert request.get_header("X-api-key") == "key-from-environment"
    assert {name for name, _ in request.header_items()} == {"X-api-key", "Accept"}
    # The key must not be copied to the target of an HTTP redirect.
    assert set(request.headers) == {"Accept"}
    assert timeout == 5.0

    runs, issues = runs_from_findall([document])
    assert len(runs[0].records) == 4
    assert issues == ()

    # Explicit arguments win over the environment; the id is path-escaped.
    clean_env.setenv("MISSING_MASS_FINDALL_BASE_URL", "http://localhost:8080/")
    fetch_findall_result("a/b c", api_key="explicit-key")
    request, _ = fake.calls[1]
    assert request.full_url == "http://localhost:8080/v1beta/findall/runs/a%2Fb%20c/result"
    assert request.get_header("X-api-key") == "explicit-key"
    fetch_findall_result("x", api_key="k", base_url="https://recorded.example")
    assert fake.calls[2][0].full_url == "https://recorded.example/v1beta/findall/runs/x/result"


def test_fetch_findall_result_missing_key(clean_env: pytest.MonkeyPatch) -> None:
    fake = FakeUrlopen()
    clean_env.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(InputError, match="PARALLEL_API_KEY"):
        fetch_findall_result("findall_x")
    clean_env.setenv("PARALLEL_API_KEY", "   ")
    with pytest.raises(InputError, match="PARALLEL_API_KEY"):
        fetch_findall_result("findall_x")
    assert fake.calls == []


def test_fetch_findall_result_errors_never_echo_the_key(clean_env: pytest.MonkeyPatch) -> None:
    secret = "do-not-print-this-value"
    failures: list[tuple[FakeUrlopen, str]] = [
        (
            FakeUrlopen(
                error=urllib.error.HTTPError(
                    "https://api.parallel.ai/x",
                    401,
                    "Unauthorized",
                    Message(),
                    stdlib_io.BytesIO(b""),
                )
            ),
            "HTTP status 401",
        ),
        (FakeUrlopen(error=urllib.error.URLError("name resolution failed")), "name resolution"),
        (FakeUrlopen(error=urllib.error.URLError(TimeoutError("timed out"))), "TimeoutError"),
        (FakeUrlopen(error=TimeoutError(f"timed out sending {secret}")), "TimeoutError"),
        (FakeUrlopen(error=ValueError(f"Invalid header value {secret}")), "ValueError"),
        (FakeUrlopen(error=http.client.IncompleteRead(b"{")), "IncompleteRead"),
        (FakeUrlopen(body=b"<html>busy</html>"), "not valid JSON"),
        (FakeUrlopen(body=b"\xff\xfe"), "not valid JSON"),
        (FakeUrlopen(body=b"[1, 2]"), "not a JSON object"),
    ]
    for fake, expected in failures:
        clean_env.setattr(urllib.request, "urlopen", fake)
        with pytest.raises(InputError, match=expected) as excinfo:
            fetch_findall_result("findall_x", api_key=secret)
        assert secret not in str(excinfo.value)
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__context__ is None or excinfo.value.__suppress_context__

    fake = FakeUrlopen()
    clean_env.setattr(urllib.request, "urlopen", fake)
    bad_calls: list[dict[str, Any]] = [
        {"findall_id": ""},
        {"findall_id": "x", "api_key": "line\nbreak"},
        {"findall_id": "x", "base_url": "ftp://recorded.example"},
        {"findall_id": "x", "base_url": "api.parallel.ai"},
        {"findall_id": "x", "timeout": 0},
        {"findall_id": "x", "timeout": float("nan")},
    ]
    for kwargs in bad_calls:
        with pytest.raises(InputError) as excinfo:
            fetch_findall_result(**{"api_key": secret, **kwargs})
        assert secret not in str(excinfo.value)
    assert fake.calls == []


# --------------------------------------------------------------------------- #
# Regression tests for degenerate input
# --------------------------------------------------------------------------- #


def test_per_run_stem_and_long_run_id_do_not_merge(tmp_path: Path) -> None:
    long_file = write_lines(tmp_path / "all.jsonl", [{"run": "r1", "name": "A"}])
    per_run_file = write_lines(tmp_path / "r1.jsonl", [{"name": "B"}])
    with pytest.raises(InputError, match="duplicate run id 'r1'"):
        load_runs([long_file, per_run_file])
    with pytest.raises(InputError, match=r"all\.jsonl:1: duplicate run id 'r1'"):
        load_runs([per_run_file, long_file])


def test_unusable_path_is_an_input_error() -> None:
    with pytest.raises(InputError, match="not a usable file path"):
        load_runs(["bad\x00name.jsonl"])


def test_damaged_findall_document_is_reported_once(tmp_path: Path) -> None:
    text = FINDALL[0].read_text(encoding="utf-8")
    assert text.count("\n") > 10
    path = tmp_path / "truncated.json"
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    result = load_runs([path], adapter="findall")
    assert result.runs == ()
    assert result.n_skipped == 1
    assert len(result.issues) == 1
    assert result.issues[0].line >= 1
    assert result.issues[0].message.startswith("invalid JSON")
    with pytest.raises(InputError, match=r"truncated\.json:\d+: invalid JSON"):
        load_runs([path], adapter="findall", strict=True)


def test_findall_accepts_one_result_and_rejects_non_sequences() -> None:
    result = json.loads(FINDALL[0].read_text(encoding="utf-8"))
    assert runs_from_findall(result) == runs_from_findall([result])
    as_tuple = {**result, "candidates": tuple(result["candidates"])}
    assert runs_from_findall([as_tuple])[0] == runs_from_findall([result])[0]
    bad_calls: list[Any] = [
        lambda: runs_from_findall(None),  # type: ignore[arg-type]
        lambda: runs_from_findall("text"),  # type: ignore[arg-type]
        lambda: runs_from_findall([result], include_statuses=None),  # type: ignore[arg-type]
        lambda: runs_from_findall([result], costs=[1.0]),  # type: ignore[arg-type]
    ]
    for call in bad_calls:
        with pytest.raises(InputError):
            call()


def test_write_runs_rejects_objects_that_are_not_runs(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    bad_inputs: list[Any] = [
        None,
        "text",
        Run("a"),
        [{"run_id": "a"}],
        [Run("a", ({"name": "A"},))],  # type: ignore[arg-type]
        [Run("a", None)],  # type: ignore[arg-type]
        [Run("a", (Record(name="A", count=2.5),))],  # type: ignore[arg-type]
    ]
    for bad in bad_inputs:
        with pytest.raises(InputError):
            write_runs(bad, out)
        assert not out.exists()


def test_integer_like_values_from_arrays_are_accepted(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    runs = runs_from_keys([np.array([3, 3, 4]), np.array(["x"])], costs=np.array([1.0, 2.0]))
    assert runs[0].records == (Record(id="3", count=2), Record(id="4"))
    assert runs[1].records == (Record(id="x"),)
    assert [run.cost for run in runs] == [1.0, 2.0]
    out = tmp_path / "out.jsonl"
    write_runs([Run("a", (Record(name="A", count=np.int64(3)),), cost=np.int64(2))], out)
    assert load_runs([out]).runs == (Run("a", (Record(name="A", count=3),), cost=2.0),)


def test_runs_from_keys_degenerate_arguments() -> None:
    bad_calls: list[Any] = [
        lambda: runs_from_keys(None),  # type: ignore[arg-type]
        lambda: runs_from_keys([["a"]], run_ids=5),  # type: ignore[arg-type]
        lambda: runs_from_keys([["a"]], costs=object()),  # type: ignore[arg-type]
        lambda: runs_from_keys([[10**5000]]),  # type: ignore[list-item]
    ]
    for call in bad_calls:
        with pytest.raises(InputError):
            call()


def test_negative_zero_cost_is_plain_zero(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "r.jsonl", ['{"run_cost": -0.0}'])
    assert repr(load_runs([path]).runs[0].cost) == "0.0"


def test_fetch_findall_result_rejects_unusable_base_url(clean_env: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no request may be sent")

    clean_env.setattr(urllib.request, "urlopen", fail)
    for base_url in (5, "https://host.example/?page=1", "https://host.example/#part"):
        with pytest.raises(InputError, match="base") as excinfo:
            fetch_findall_result("x", api_key="k-value", base_url=base_url)  # type: ignore[arg-type]
        assert "k-value" not in str(excinfo.value)


# ------------------------------------------------------------- one file per run


def test_write_run_files_round_trip(tmp_path: Path) -> None:
    runs = (
        Run(
            "alpha",
            (
                Record(id="1", name="Acme", url="https://acme.example", location="Oslo", count=2),
                Record(name="Globex"),
            ),
            2.5,
        ),
        Run("beta", (), None),
        Run("gamma", (Record(id="3"),), None),
    )
    paths = write_run_files(runs, tmp_path / "out" / "nested")
    assert [p.name for p in paths] == ["alpha.jsonl", "beta.jsonl", "gamma.jsonl"]
    loaded = load_runs(paths)
    assert loaded.runs == runs
    assert loaded.n_skipped == 0
    first = paths[0].read_text(encoding="utf-8").splitlines()
    assert json.loads(first[0]) == {"run_cost": 2.5}
    assert len(first) == 3
    # The run id is the file stem; records carry no run field.
    assert all("run" not in json.loads(line) for line in first[1:])
    # An empty run still gets a file that loads as an empty run.
    assert paths[1].read_text(encoding="utf-8").strip() != ""
    # A run with records and no cost needs no metadata record.
    assert len(paths[2].read_text(encoding="utf-8").splitlines()) == 1


def test_write_run_files_and_write_runs_agree(tmp_path: Path) -> None:
    runs = (
        Run("a", (Record(id="x"), Record(id="y", count=3)), 1.0),
        Run("b", (Record(id="y"), Record(name="Initech", location="Austin")), 4.0),
    )
    per_run = load_runs(write_run_files(runs, tmp_path / "per_run")).runs
    write_runs(runs, tmp_path / "long.jsonl")
    long = load_runs([tmp_path / "long.jsonl"]).runs
    assert per_run == long == runs


@pytest.mark.parametrize("run_id", ["a/b", "a\\b", ".hidden", "nul\x00byte"])
def test_write_run_files_rejects_ids_that_are_not_file_names(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(InputError, match="file name"):
        write_run_files([Run(run_id, (Record(id="1"),))], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_write_run_files_validates_everything_before_writing(tmp_path: Path) -> None:
    runs = [Run("ok", (Record(id="1"),)), Run("bad/name", (Record(id="2"),))]
    with pytest.raises(InputError):
        write_run_files(runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(InputError):
        write_run_files([Run("same", (Record(id="1"),)), Run("same", ())], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_write_run_files_reports_an_unusable_directory(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match="output directory"):
        write_run_files([Run("a", (Record(id="1"),))], blocker / "sub")
