"""Tests for entity resolution."""

from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass.core import Estimate, InsufficientDataError, MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.records import Record, Run
from missing_mass.resolution import (
    DomainNormalizer,
    IdNormalizer,
    Merge,
    NameLocationNormalizer,
    NameNormalizer,
    Normalizer,
    Resolution,
    ResolutionConfig,
    ResolutionError,
    default_normalizers,
    normalize_location,
    normalize_name,
    registered_domain,
    resolve,
    similarity,
    threshold_sensitivity,
)

# --------------------------------------------------------------------- domains


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("cognition.ai", "cognition.ai"),
        ("COGNITION.AI", "cognition.ai"),
        ("https://www.example.com/path?q=1#top", "example.com"),
        ("http://Shop.Example.COM:8080/cart", "example.com"),
        ("example.com.", "example.com"),
        ("www.example.com", "example.com"),
        ("www.www.example.com", "example.com"),
        ("//cdn.example.org/lib.js", "example.org"),
        ("example.com?utm=1", "example.com"),
        ("https://reader:guest@docs.example.net/", "example.net"),
        ("https://www.bbc.co.uk/news", "bbc.co.uk"),
        ("news.shop.example.com.au", "example.com.au"),
        ("toyota.co.jp", "toyota.co.jp"),
        ("loja.exemplo.com.br", "exemplo.com.br"),
        ("a.b.co.in", "b.co.in"),
        ("x.co.nz", "x.co.nz"),
        ("tienda.ejemplo.com.mx", "ejemplo.com.mx"),
        ("www.shop.co.za", "shop.co.za"),
        ("x.y.com.sg", "y.com.sg"),
        ("portal.example.com.cn", "example.com.cn"),
        ("charity.org.uk", "charity.org.uk"),
        ("www.cam.ac.uk", "cam.ac.uk"),
        ("service.gov.uk", "service.gov.uk"),
        ("magaza.com.tr", "magaza.com.tr"),
        ("diario.com.ar", "diario.com.ar"),
        ("shop.brand.co.kr", "brand.co.kr"),
        ("isp.ne.jp", "isp.ne.jp"),
        ("club.or.jp", "club.or.jp"),
        ("  https://example.io/  ", "example.io"),
        ("bücher.example", "bücher.example"),
        ("", None),
        ("   ", None),
        ("localhost", None),
        ("co.uk", None),
        ("192.168.0.1", None),
        ("http://10.0.0.1:8000/x", None),
        ("http://[2001:db8::1]/", None),
        ("2001:db8::1", None),
        ("a..b.com", None),
        ("-bad-.com", None),
        ("http://exa mple.com", None),
        ("example.com:port", None),
        ("http://", None),
        ("not a url", None),
        ("x" * 70 + ".com", None),
    ],
)
def test_registered_domain_table(url: str, expected: str | None) -> None:
    assert registered_domain(url) == expected


def test_registered_domain_rejects_non_strings() -> None:
    assert registered_domain(None) is None  # type: ignore[arg-type]
    assert registered_domain(42) is None  # type: ignore[arg-type]


@given(st.text(max_size=60))
def test_registered_domain_never_raises_and_is_idempotent(text: str) -> None:
    domain = registered_domain(text)
    if domain is not None:
        assert registered_domain(domain) == domain


# ----------------------------------------------------------------------- names


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Acme, Inc.", "acme"),
        ("ACME Corporation Ltd.", "acme"),
        ("Acme Co., Ltd.", "acme"),
        ("Café & Bar S.A.", "cafe and bar"),
        ("Müller GmbH", "muller"),
        ("Straße 5 AG", "strasse 5"),
        ("Luigi's Pizza", "luigis pizza"),
        ("Luigi\u2019s   Pizza", "luigis pizza"),
        ("Smith-Jones Books (Paris)", "smith jones books paris"),
        ("AT&T", "at and t"),
        ("  Blue\tHarbor\nBooks  ", "blue harbor books"),
        ("Inc", "inc"),
        ("Co. Ltd", "co"),
        ("Limited Company", "limited"),
        ("Nordic Oy Ab", "nordic"),
        ("Société Générale SA", "societe generale"),
        ("".join(chr(ord(ch) + 0xFEE0) for ch in "Fullwidth") + " Books", "fullwidth books"),
        ("", ""),
        ("  ", ""),
        ("!!!", ""),
    ],
)
def test_normalize_name_table(name: str, expected: str) -> None:
    assert normalize_name(name) == expected


def test_normalize_location() -> None:
    assert normalize_location("  Portland,  OR ") == "portland or"
    assert normalize_location("São Paulo") == "sao paulo"


@given(st.text(max_size=40))
def test_normalize_name_is_idempotent(text: str) -> None:
    once = normalize_name(text)
    assert normalize_name(once) == once
    assert once == once.strip()
    assert "  " not in once


def test_normalize_name_rejects_non_strings() -> None:
    with pytest.raises(ResolutionError):
        normalize_name(None)  # type: ignore[arg-type]


# ------------------------------------------------------------------ similarity


def test_similarity_known_values() -> None:
    assert similarity("Acme", "ACME Inc.") == 1.0
    assert similarity("", "") == 1.0
    assert similarity("Acme", "") == 0.0
    assert similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)
    assert similarity("Blue Harbor Books", "Blue Harbour Books") == pytest.approx(1 - 1 / 18)
    assert similarity("abc", "xyz") == 0.0


def _reference_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_short_text = st.text(alphabet="abcd e", max_size=14)


@given(_short_text, _short_text)
def test_similarity_properties(a: str, b: str) -> None:
    s = similarity(a, b)
    assert 0.0 <= s <= 1.0
    assert s == similarity(b, a)
    assert similarity(a, a) == 1.0
    left, right = normalize_name(a), normalize_name(b)
    longest = max(len(left), len(right))
    if longest:
        assert s == pytest.approx(1 - _reference_distance(left, right) / longest)
    assert (s == 1.0) == (left == right)


@given(_short_text, _short_text, st.integers(min_value=0, max_value=6))
def test_bounded_distance_matches_reference(a: str, b: str, limit: int) -> None:
    from missing_mass.resolution import _bounded_distance

    exact = _reference_distance(a, b)
    assert _bounded_distance(a, b, limit) == (exact if exact <= limit else limit + 1)


# -------------------------------------------------------------------- scenario


def _scenario() -> list[Run]:
    return [
        Run(
            "r1",
            (
                Record(name="Northwind Traders Inc.", url="https://www.northwind-traders.com/a"),
                Record(name="Blue Harbor Books", location="Portland, OR"),
                Record(name="Granite Peak Software", id="gps-1"),
                Record(name="Blue Harbor Books", location="Portland OR", count=2),
            ),
            cost=1.5,
        ),
        Run(
            "r2",
            (
                Record(name="NORTHWIND TRADERS", url="northwind-traders.com"),
                Record(name="Blue Harbour Books"),
                Record(name="Cedar & Stone Bakery"),
            ),
            cost=2.0,
        ),
        Run(
            "r3",
            (
                Record(name="Northwind Trading Company", url="http://shop.northwind-traders.com"),
                Record(name="Granite Peak Software, LLC"),
                Record(name="Cedar and Stone Bakery Ltd"),
                Record(name="Lakeside Diner"),
            ),
            cost=0.5,
        ),
    ]


def test_scenario_clusters_history_and_explanations() -> None:
    res = resolve(_scenario())
    assert [e.key for e in res.entities] == [
        "domain:northwind-traders.com",
        "name:blue harbor books|portland or",
        "id:gps-1",
        "name:cedar and stone bakery|",
        "name:lakeside diner|",
    ]
    northwind, blue, granite, cedar, lakeside = res.entities
    assert northwind.name == "NORTHWIND TRADERS"
    assert northwind.aliases == ("Northwind Traders Inc.", "Northwind Trading Company")
    assert northwind.runs == ("r1", "r2", "r3")
    assert northwind.n_records == 3
    assert blue.name == "Blue Harbor Books"
    assert blue.aliases == ("Blue Harbour Books",)
    assert blue.n_records == 3
    assert granite.name == "Granite Peak Software"
    assert granite.aliases == ("Granite Peak Software, LLC",)
    assert granite.runs == ("r1", "r3")
    assert cedar.name == "Cedar & Stone Bakery"
    assert cedar.runs == ("r2", "r3")
    assert lakeside.runs == ("r3",)

    history = res.history
    assert history.run_ids == ("r1", "r2", "r3")
    assert history.entity_ids == tuple(e.key for e in res.entities)
    assert history.costs == (1.5, 2.0, 0.5)
    np.testing.assert_array_equal(
        history.counts, [[1, 1, 1], [3, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 1]]
    )
    np.testing.assert_array_equal(
        history.incidence.astype(int), [[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 1]]
    )

    assert res.merges == (
        Merge(
            "exact",
            "domain",
            "northwind-traders.com",
            1.0,
            "name=northwind traders, domain=northwind-traders.com",
            "name=northwind trading, domain=northwind-traders.com",
            True,
            "same domain key",
        ),
        Merge(
            "exact",
            "name",
            "granite peak software",
            1.0,
            "name=granite peak software",
            "name=granite peak software, id=gps-1",
            True,
            "same name key",
        ),
        Merge(
            "fuzzy",
            None,
            None,
            1.0 - 1 / 18,
            "blue harbor books",
            "blue harbour books",
            True,
            "name similarity 0.944 >= threshold 0.9",
        ),
    )
    assert res.stats["n_records"] == 11
    assert res.stats["n_dropped"] == 0
    assert res.stats["n_within_run_duplicates"] == 1
    assert res.stats["n_entities"] == 5
    assert res.stats["n_exact_merges"] == 2
    assert res.stats["n_fuzzy_merges"] == 1
    assert res.stats["n_vetoed"] == 0

    lines = res.explain("name:blue harbor books|portland or")
    assert lines[0].startswith("name:blue harbor books|portland or: 'Blue Harbor Books', 3 record")
    assert "also seen as 'Blue Harbour Books'" in lines[0]
    assert lines[1:] == [
        "fuzzy [score 0.944] merged: blue harbor books <-> blue harbour books "
        "(name similarity 0.944 >= threshold 0.9)"
    ]
    assert res.explain("id:gps-1")[1].startswith("exact [name=granite peak software] merged")
    assert res.explain("name:lakeside diner|")[1].startswith("no links")
    with pytest.raises(KeyError):
        res.explain("name:unknown|")

    payload = json.loads(json.dumps(res.to_dict()))
    assert payload["stats"]["n_entities"] == 5
    assert payload["config"] == {"threshold": 0.9, "fuzzy": True, "max_block_size": 400}
    assert len(payload["merges"]) == 3
    assert payload["entities"][0]["key"] == "domain:northwind-traders.com"


def test_scenario_without_fuzzy_keeps_spelling_variants_apart() -> None:
    for config in (ResolutionConfig(fuzzy=False), ResolutionConfig(threshold=1.01)):
        res = resolve(_scenario(), config)
        assert res.stats["n_entities"] == 6
        assert res.stats["n_fuzzy_merges"] == 0
        assert "name:blue harbour books|" in res.history.entity_ids


def test_matches_from_runs_semantics() -> None:
    runs = [
        Run("a", (Record(id="x"), Record(id="y"), Record(id="x"))),
        Run("b", (Record(id="z"), Record(id="x"))),
    ]
    res = resolve(runs)
    reference = CaptureHistory.from_runs([["id:x", "id:y", "id:x"], ["id:z", "id:x"]], ["a", "b"])
    assert res.history.entity_ids == reference.entity_ids
    np.testing.assert_array_equal(res.history.counts, reference.counts)
    assert res.history.costs is None
    assert res.entities[0].name == "x"


# ------------------------------------------------------------------------ veto


def test_same_name_different_domains_are_two_entities() -> None:
    runs = [
        Run("r1", (Record(name="Summit Coffee", url="summitcoffee.com"),)),
        Run("r2", (Record(name="Summit Coffee", url="https://summit-coffee.co.uk/menu"),)),
    ]
    res = resolve(runs)
    assert {e.key for e in res.entities} == {
        "domain:summitcoffee.com",
        "domain:summit-coffee.co.uk",
    }
    assert res.stats["n_vetoed"] == 1
    (veto,) = res.merges
    assert not veto.accepted
    assert veto.kind == "exact"
    assert veto.normalizer == "name"
    assert veto.reason == "vetoed: different domains (summit-coffee.co.uk vs summitcoffee.com)"
    for entity in res.entities:
        assert any("kept apart" in line for line in res.explain(entity.key))


def test_different_ids_veto_exact_and_fuzzy_links() -> None:
    runs = [
        Run("r1", (Record(id="1", name="Harborview Restaurant"),)),
        Run("r2", (Record(id="2", name="Harborview Restaurant"),)),
        Run("r3", (Record(id="3", name="Harbourview Restaurant"),)),
    ]
    res = resolve(runs)
    assert [e.key for e in res.entities] == ["id:1", "id:2", "id:3"]
    assert res.stats["n_vetoed"] >= 2
    assert all(not m.accepted and "different ids" in m.reason for m in res.merges)
    assert {m.kind for m in res.merges} == {"exact", "fuzzy"}


def test_same_id_overrides_domain_disagreement() -> None:
    runs = [
        Run("r1", (Record(id="7", name="Old Mill Press", url="oldmill.com"),)),
        Run("r2", (Record(id="7", name="Old Mill Press", url="oldmillpress.org"),)),
        Run("r3", (Record(name="Old Mill Press", url="unrelated.net"),)),
    ]
    res = resolve(runs)
    assert sorted(e.key for e in res.entities) == ["domain:unrelated.net", "id:7"]
    np.testing.assert_array_equal(res.history.counts, [[1, 1, 0], [0, 0, 1]])


def test_unidentified_record_joins_an_identified_cluster() -> None:
    runs = [
        Run("r1", (Record(name="Quill & Ink", url="quillink.com"),)),
        Run("r2", (Record(name="Quill and Ink"),)),
    ]
    res = resolve(runs)
    assert [e.key for e in res.entities] == ["domain:quillink.com"]


# ----------------------------------------------------------------- normalisers


def test_builtin_normalizers() -> None:
    record = Record(
        id=" abc ", name="Acme Inc.", url="https://www.acme.com/x", location="Austin, TX"
    )
    assert IdNormalizer().key(record) == "abc"
    assert DomainNormalizer().key(record) == "acme.com"
    assert NameLocationNormalizer().key(record) == "acme|austin tx"
    assert NameNormalizer().key(record) == "acme"
    empty = Record()
    for normalizer in default_normalizers():
        assert isinstance(normalizer, Normalizer)
        assert normalizer.key(empty) is None
    assert [n.strong for n in default_normalizers()] == [True, True, False, False]
    assert NameLocationNormalizer().key(Record(name="Acme")) is None


class _InitialNormalizer:
    name = "initial"
    strong = False

    def key(self, record: Record) -> str | None:
        return record.name[:1].lower() if record.name else None


def test_custom_normalizers() -> None:
    runs = [
        Run("r1", (Record(name="Alder Books"), Record(name="Birch Cafe"))),
        Run("r2", (Record(name="Aspen Tools"), Record(url="example.com"))),
    ]
    res = resolve(runs, ResolutionConfig(fuzzy=False), [_InitialNormalizer()])
    assert [e.key for e in res.entities] == ["name:alder books|", "name:birch cafe|"]
    assert res.entities[0].aliases == ("Aspen Tools",)
    assert res.stats["n_dropped"] == 1
    assert res.merges[0].normalizer == "initial"

    only_location = resolve(
        [Run("r1", (Record(name="Corner Bistro", location="Lyon"),)),
         Run("r2", (Record(name="Corner Bistro", location="Turin"),))],
        ResolutionConfig(fuzzy=False),
        [NameLocationNormalizer()],
    )  # fmt: skip
    assert only_location.stats["n_entities"] == 2

    with pytest.raises(ResolutionError):
        resolve(runs, normalizers=[object()])  # type: ignore[list-item]


def test_colliding_canonical_keys_are_disambiguated() -> None:
    runs = [Run("r1", (Record(id="1", name="Elm Works"), Record(id="1", name="Oak Works")))]
    res = resolve(runs, ResolutionConfig(fuzzy=False), [NameNormalizer()])
    assert [e.key for e in res.entities] == ["id:1", "id:1#2"]


# ------------------------------------------------------------ order invariance

_POOL = [
    Record(name="Northwind Traders Inc.", url="northwind-traders.com"),
    Record(name="Northwind Traders"),
    Record(name="Northwind Trading", url="shop.northwind-traders.com"),
    Record(name="Northwind Traders", url="northwind.org"),
    Record(name="Blue Harbor Books", location="Portland"),
    Record(name="Blue Harbour Books"),
    Record(name="Blue Harbor Book", id="b1"),
    Record(name="Blue Harbor Books", id="b2", count=3),
    Record(name="Granite Peak Software", id="g1"),
    Record(name="Granite Peak Softwares"),
    Record(name="Granite Peak Software", url="granitepeak.dev"),
    Record(name="Cedar & Stone Bakery"),
    Record(name="Cedar and Stone Bakery Ltd", url="cedarstone.co.uk"),
    Record(url="cedarstone.co.uk"),
    Record(id="g1"),
    Record(),
    Record(name="Lakeside Diner", location="Madison"),
    Record(name="Lakeside Diner", location="Geneva"),
]


def _snapshot(res: Resolution) -> dict[str, object]:
    out: dict[str, object] = {}
    for row, entity in enumerate(res.entities):
        cells = {
            run: int(res.history.counts[row, t])
            for t, run in enumerate(res.history.run_ids)
            if res.history.counts[row, t]
        }
        out[entity.key] = (entity.name, entity.n_records, entity.aliases, cells)
    return out


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.lists(st.sampled_from(_POOL), max_size=8), min_size=1, max_size=4),
    st.randoms(use_true_random=False),
)
def test_partition_is_invariant_to_record_and_run_order(
    groups: list[list[Record]], rng: random.Random
) -> None:
    runs = [Run(f"run{t}", tuple(group)) for t, group in enumerate(groups)]
    base = resolve(runs)
    shuffled = []
    for run in runs:
        records = list(run.records)
        rng.shuffle(records)
        shuffled.append(Run(run.run_id, tuple(records)))
    rng.shuffle(shuffled)
    other = resolve(shuffled)
    assert _snapshot(other) == _snapshot(base)
    assert sorted(other.merges, key=repr) == sorted(base.merges, key=repr)
    assert other.merges == base.merges
    assert other.history.run_ids == tuple(run.run_id for run in shuffled)
    assert len(set(base.history.entity_ids)) == base.history.n_observed
    assert sum(e.n_records for e in base.entities) == (
        base.stats["n_records"] - base.stats["n_dropped"]
    )


# ----------------------------------------------------------------- sensitivity


def _lincoln_petersen(history: CaptureHistory) -> Estimate:
    if history.n_runs < 2 or history.overlap(0, 1) == 0:
        raise InsufficientDataError("need two overlapping runs")
    n1, n2 = (int(v) for v in history.run_sizes[:2])
    n_hat = n1 * n2 / history.overlap(0, 1)
    return Estimate(
        "lp", n_hat, 1.0, n_hat - 1, n_hat + 1, 0.95, "wald", history.n_observed, history.n_runs
    )


def _typo_runs() -> list[Run]:
    base = [
        "Northwind Traders",
        "Blue Harbor Books",
        "Granite Peak Software",
        "Cedar and Stone Bakery",
        "Lakeside Diner and Grill",
        "Juniper Street Hardware",
        "Old Mill Printing Press",
    ]
    variants = [name.replace("e", "a", 1) for name in base]
    doubled = [name[:5] + name[4:] + "s" for name in base]
    return [
        Run("r1", tuple(Record(name=n) for n in base)),
        Run("r2", tuple(Record(name=n) for n in variants[:5] + base[5:6])),
        Run("r3", tuple(Record(name=n) for n in doubled)),
    ]


def test_threshold_sensitivity_is_monotone() -> None:
    thresholds = [1.5, 1.0, 0.97, 0.95, 0.9, 0.85, 0.8, 0.6]
    rows = threshold_sensitivity(_typo_runs(), thresholds, _lincoln_petersen)
    assert [row.threshold for row in rows] == thresholds
    sizes = [row.n_entities for row in rows]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] > sizes[-1]
    assert rows[0].n_fuzzy_merges == 0
    assert rows[0].n_entities == rows[1].n_entities
    merges = [row.n_fuzzy_merges for row in rows]
    assert merges == sorted(merges)
    assert all(math.isfinite(row.n_hat) and 0 < row.recall <= 1 for row in rows)
    assert all(row.ci_low < row.n_hat < row.ci_high for row in rows)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.lists(st.sampled_from(_POOL), max_size=8), min_size=1, max_size=3))
def test_lower_threshold_never_gives_more_entities(groups: list[list[Record]]) -> None:
    runs = [Run(f"run{t}", tuple(group)) for t, group in enumerate(groups)]
    rows = threshold_sensitivity(runs, [2.0, 0.95, 0.9, 0.8, 0.5], _lincoln_petersen)
    sizes = [row.n_entities for row in rows]
    assert sizes == sorted(sizes, reverse=True)


def test_threshold_sensitivity_reports_nan_when_estimator_cannot_run() -> None:
    runs = [Run("only", (Record(name="Lakeside Diner"),))]
    (row,) = threshold_sensitivity(runs, [0.9], _lincoln_petersen)
    assert row.n_entities == 1
    assert all(math.isnan(v) for v in (row.n_hat, row.ci_low, row.ci_high, row.recall))
    assert threshold_sensitivity(runs, [], _lincoln_petersen) == []
    with pytest.raises(ResolutionError):
        threshold_sensitivity(runs, [float("nan")], _lincoln_petersen)
    with pytest.raises(ResolutionError):
        threshold_sensitivity(runs, [0.0], _lincoln_petersen)


# ------------------------------------------------------------ degenerate input


def test_no_runs() -> None:
    res = resolve([])
    assert res.entities == ()
    assert res.merges == ()
    assert res.history.counts.shape == (0, 0)
    assert res.history.costs is None
    assert res.stats["n_runs"] == 0
    assert res.stats["n_entities"] == 0


def test_empty_runs_keep_their_columns() -> None:
    res = resolve([Run("a"), Run("b", (Record(name="Lakeside Diner"),)), Run("c")])
    assert res.history.run_ids == ("a", "b", "c")
    np.testing.assert_array_equal(res.history.counts, [[0, 1, 0]])
    all_empty = resolve([Run("a", cost=1.0), Run("b", cost=2.0)])
    assert all_empty.history.counts.shape == (0, 2)
    assert all_empty.history.costs == (1.0, 2.0)


def test_unresolvable_records_are_dropped_and_counted() -> None:
    runs = [
        Run(
            "a",
            (
                Record(),
                Record(name="   "),
                Record(name="?!"),
                Record(url="not a url"),
                Record(location="Oslo"),
                Record(id="  "),
                Record(name="Lakeside Diner"),
            ),
        ),
        Run("b", (Record(url="10.0.0.1"),)),
    ]
    res = resolve(runs)
    assert res.stats["n_records"] == 8
    assert res.stats["n_dropped"] == 7
    assert [e.key for e in res.entities] == ["name:lakeside diner|"]
    np.testing.assert_array_equal(res.history.counts, [[1, 0]])


def test_costs_only_when_every_run_has_one() -> None:
    record = Record(name="Lakeside Diner")
    assert resolve([Run("a", (record,), 1.0), Run("b", (record,))]).history.costs is None
    assert resolve([Run("a", (record,), 1.0), Run("b", (record,), 0.0)]).history.costs == (1.0, 0.0)


def test_total_overlap_and_single_run() -> None:
    records = tuple(Record(name=f"Bookshop number {word}") for word in ("one", "two", "three"))
    res = resolve([Run("a", records), Run("b", records), Run("c", records)])
    np.testing.assert_array_equal(res.history.counts, np.ones((3, 3), dtype=np.int64))
    single = resolve([Run("a", records + records)])
    np.testing.assert_array_equal(single.history.counts, [[2], [2], [2]])
    assert single.stats["n_within_run_duplicates"] == 3


def test_non_string_fields_are_coerced() -> None:
    runs = [Run("a", (Record(id=17, name=2024),)), Run("b", (Record(id="17"),))]  # type: ignore[arg-type]
    res = resolve(runs)
    assert [e.key for e in res.entities] == ["id:17"]
    assert res.entities[0].name == "2024"


@pytest.mark.parametrize(
    "runs",
    [
        "not runs",
        [Run("a"), Run("a")],
        [Run("")],
        ["a"],
        [Run("a", ("x",))],  # type: ignore[arg-type]
        [Run("a", (Record(name="Lakeside Diner", count=0),))],
        [Run("a", (Record(name="Lakeside Diner", count=-3),))],
        [Run("a", (Record(name="Lakeside Diner", count=1.5),))],  # type: ignore[arg-type]
        [Run("a", (Record(name="Lakeside Diner", count=True),))],
        [Run("a", (Record(name=["Lakeside Diner"]),))],  # type: ignore[arg-type]
        [Run("a", (Record(name="Lakeside Diner"),), cost=-1.0)],
        [Run("a", (Record(name="Lakeside Diner"),), cost=float("nan"))],
        [Run("a", (Record(name="Lakeside Diner"),), cost="cheap")],  # type: ignore[arg-type]
        [Run("a", 5)],  # type: ignore[arg-type]
        [Run("a", (Record(name="Lakeside Diner", count=2**63),))],
        [Run("a", (Record(name="Lakeside Diner", count=2**62),) * 2)],
    ],
)
def test_malformed_input_raises_package_error(runs: list[Run]) -> None:
    with pytest.raises(ResolutionError) as info:
        resolve(runs)
    assert isinstance(info.value, MissingMassError)
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0.0},
        {"threshold": -1.0},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": "high"},
        {"max_block_size": 1},
        {"max_block_size": 2.5},
    ],
)
def test_invalid_config(kwargs: dict[str, object]) -> None:
    with pytest.raises(ResolutionError):
        ResolutionConfig(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ResolutionError):
        resolve([], config="default")  # type: ignore[arg-type]


def test_large_counts_are_kept_exactly() -> None:
    res = resolve([Run("a", (Record(name="Lakeside Diner", count=10**15),))])
    assert int(res.history.counts[0, 0]) == 10**15


def test_very_long_names_and_unusual_text() -> None:
    long_name = "Lakeside Diner " * 400
    runs = [
        Run("a", (Record(name=long_name), Record(name="\u0000\ud7ff Books 書店"))),
        Run("b", (Record(name=long_name + "x"),)),
    ]
    res = resolve(runs)
    assert res.stats["n_entities"] == 2
    assert res.stats["n_fuzzy_merges"] == 1


# -------------------------------------------------------------- blocking, scale


def test_blocking_finds_typos_at_either_end() -> None:
    runs = [
        Run("a", (Record(name="Juniper Street Hardware"), Record(name="Old Mill Printing Press"))),
        Run("b", (Record(name="Xuniper Street Hardware"), Record(name="Old Mill Printing Presz"))),
        Run("c", (Record(name="Juniper Stret Hardware"),)),
    ]
    res = resolve(runs)
    assert res.stats["n_entities"] == 2
    assert res.stats["n_fuzzy_merges"] == 3


def test_oversized_blocks_are_split_and_reported() -> None:
    names = [f"{a}{b}{c} lantern works" for a in "abcdef" for b in "abcdef" for c in "abcdef"]
    runs = [Run("a", tuple(Record(name=name) for name in names))]
    small = resolve(runs, ResolutionConfig(max_block_size=20))
    assert small.stats["n_capped_blocks"] >= 1
    assert small.stats["n_blocks"] > 3
    full = resolve(runs, ResolutionConfig(max_block_size=1000))
    assert full.stats["n_capped_blocks"] == 0
    assert small.stats["n_comparisons"] < full.stats["n_comparisons"]
    assert small.stats["n_entities"] >= full.stats["n_entities"]


def test_twenty_thousand_distinct_names_resolve_quickly() -> None:
    rng = random.Random(20240)
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = ["".join(rng.choice(letters) for _ in range(rng.randint(4, 9))) for _ in range(3000)]
    names: set[str] = set()
    while len(names) < 20000:
        names.add(" ".join(rng.choice(words) for _ in range(rng.randint(2, 3))))
    records = [Record(name=name) for name in sorted(names)]
    runs = [Run("a", tuple(records[:12000])), Run("b", tuple(records[8000:]))]
    start = time.perf_counter()
    res = resolve(runs)
    elapsed = time.perf_counter() - start
    assert elapsed < 10.0
    assert res.stats["n_names"] == 20000
    assert res.stats["n_records"] == 24000
    assert res.history.n_observed + res.stats["n_fuzzy_merges"] == 20000
    assert res.history.overlap(0, 1) >= 4000


def test_equal_looking_records_of_different_types_are_resolved_separately() -> None:
    runs = [Run("a", (Record(id=1), Record(id=True), Record(id=1.0)))]  # type: ignore[arg-type]
    res = resolve(runs)
    assert sorted(e.key for e in res.entities) == ["id:1", "id:1.0", "id:True"]


def test_entity_without_a_name_is_displayed_by_its_identifier() -> None:
    runs = [Run("a", (Record(url="https://www.example.org/x"), Record(id="k9")))]
    res = resolve(runs)
    assert [(e.key, e.name, e.aliases) for e in res.entities] == [
        ("domain:example.org", "example.org", ()),
        ("id:k9", "k9", ()),
    ]


def test_many_conflicting_ids_under_one_name_stay_linear() -> None:
    records = tuple(Record(id=f"branch-{i:04d}", name="Corner Bakery") for i in range(3000))
    start = time.perf_counter()
    res = resolve([Run("a", records), Run("b", (Record(name="Corner Bakery"),))])
    assert time.perf_counter() - start < 5.0
    assert res.stats["n_entities"] == 3000
    assert res.history.detections.max() == 2
    assert res.entities[0].key == "id:branch-0000"
    assert res.entities[0].runs == ("a", "b")


def _plain_levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@given(
    st.text(alphabet="ab ", max_size=6),
    st.text(alphabet="ab ", max_size=8),
    st.text(alphabet="ab ", max_size=8),
    st.text(alphabet="ab ", max_size=6),
    st.integers(min_value=0, max_value=9),
)
@settings(max_examples=300, deadline=None)
def test_banded_distance_matches_the_full_table_with_shared_ends(
    head: str, left: str, right: str, tail: str, limit: int
) -> None:
    from missing_mass.resolution import _bounded_distance

    a, b = head + left + tail, head + right + tail
    exact = _plain_levenshtein(a, b)
    assert _bounded_distance(a, b, limit) == (exact if exact <= limit else limit + 1)


def test_long_names_with_a_long_shared_prefix_resolve_quickly() -> None:
    # Regression: the shared prefix used to be skipped one interpreted step per character.
    stem = "north " * 500
    names = [f"{stem}{i:03d}" for i in range(200)]
    start = time.perf_counter()
    res = resolve([Run("a", tuple(Record(name=name) for name in names))])
    assert time.perf_counter() - start < 3.0
    assert res.stats["n_names"] == 200
    assert res.stats["n_entities"] == 1
    assert similarity(names[0], names[1]) == pytest.approx(1.0 - 1.0 / len(names[0]))
