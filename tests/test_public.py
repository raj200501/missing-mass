"""Replay on a public test collection: parsing, download, passes, report.

The tests use a small invented collection in the same format
(``tests/fixtures/cisi_mini``) and never touch the network.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pytest

from missing_mass.bench.public import (
    COLLECTION_FILES,
    STOP_WORDS,
    PublicDataError,
    content_terms,
    fetch_collection,
    formulations,
    load_collection,
    public_markdown,
    run_public_replay,
)
from missing_mass.bench.report import render_public, run_benchmarks
from missing_mass.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "cisi_mini"


# --------------------------------------------------------------------- loading


def test_fixture_collection_is_read_completely() -> None:
    collection = load_collection(FIXTURE)
    assert len(collection.documents) == 50
    assert sorted(collection.queries) == [1, 2, 3, 4, 5, 6]
    assert sorted(collection.relevant) == [1, 2, 3, 5, 6]
    assert [len(collection.relevant[q]) for q in (1, 2, 3, 5, 6)] == [14, 14, 14, 2, 14]
    # Title and body are both part of the document text; the author field is not.
    assert collection.documents[1].startswith("Rules and card in public libraries\n")
    assert "Example, A." not in collection.documents[1]
    assert collection.queries[6] == "citation ranking"
    assert len(collection.sha256) == 64


def test_checksum_identifies_the_files_that_were_read(tmp_path: Path) -> None:
    for name in COLLECTION_FILES:
        (tmp_path / name).write_bytes((FIXTURE / name).read_bytes())
    same = load_collection(tmp_path)
    assert same.sha256 == load_collection(FIXTURE).sha256
    with (tmp_path / "CISI.QRY").open("a", encoding="ascii") as handle:
        handle.write(".I 7\n.W\nshelf arrangement\n")
    assert load_collection(tmp_path).sha256 != same.sha256


def _write(directory: Path, documents: str, queries: str, judgements: str) -> Path:
    (directory / "CISI.ALL").write_text(documents, encoding="ascii")
    (directory / "CISI.QRY").write_text(queries, encoding="ascii")
    (directory / "CISI.REL").write_text(judgements, encoding="ascii")
    return directory


_DOCS = ".I 1\n.T\nShelf order\n.W\nA note on shelf order.\n.I 2\n.T\nLoans\n.W\nLoan periods.\n"
_QUERIES = ".I 1\n.W\nshelf order in libraries\n"


def test_crlf_line_ends_and_blank_judgement_lines_are_accepted(tmp_path: Path) -> None:
    _write(tmp_path, _DOCS.replace("\n", "\r\n"), _QUERIES, "\r\n     1      2\t0\t0.0\r\n\r\n")
    collection = load_collection(tmp_path)
    assert collection.documents == {
        1: "Shelf order\nA note on shelf order.",
        2: "Loans\nLoan periods.",
    }
    assert collection.relevant == {1: frozenset({2})}


@pytest.mark.parametrize(
    ("documents", "queries", "judgements", "message"),
    [
        (".I one\n.W\ntext\n", _QUERIES, "1 1\n", r"CISI\.ALL, line 1: malformed record header"),
        (_DOCS + ".I 1\n.W\nagain\n", _QUERIES, "1 1\n", r"record 1 appears twice"),
        (".W\ntext\n", _QUERIES, "1 1\n", r"CISI\.ALL, line 1: field before the first record"),
        (".I 1\nstray\n", _QUERIES, "1 1\n", r"CISI\.ALL, line 2: text outside a field"),
        ("", _QUERIES, "", r"CISI\.ALL holds no documents"),
        (_DOCS, _QUERIES, "1 x\n", r"CISI\.REL, line 1: malformed relevance judgement"),
        (_DOCS, _QUERIES, "1\n", r"CISI\.REL, line 1: malformed relevance judgement"),
        (_DOCS, _QUERIES, "9 1\n", r"judges query 9, which CISI\.QRY does not hold"),
        (_DOCS, _QUERIES, "1 7\n", r"judges document 7 for query 1"),
    ],
)
def test_malformed_collections_are_refused_with_the_place_of_the_problem(
    tmp_path: Path, documents: str, queries: str, judgements: str, message: str
) -> None:
    _write(tmp_path, documents, queries, judgements)
    with pytest.raises(PublicDataError, match=message):
        load_collection(tmp_path)


def test_a_missing_file_names_the_file_and_the_remedy(tmp_path: Path) -> None:
    with pytest.raises(PublicDataError, match=r"CISI\.ALL cannot be read.*--download"):
        load_collection(tmp_path)


# -------------------------------------------------------------------- download


def _archive(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _fixture_members(prefix: str = "") -> dict[str, bytes]:
    return {prefix + name: (FIXTURE / name).read_bytes() for name in COLLECTION_FILES}


def test_download_verifies_the_checksum_and_extracts_the_three_files(tmp_path: Path) -> None:
    data = _archive({**_fixture_members("cisi/"), "cisi/README": b"not needed"})
    source = tmp_path / "collection.tar.gz"
    source.write_bytes(data)
    target = tmp_path / "data"
    returned = fetch_collection(
        target, url=source.as_uri(), sha256=hashlib.sha256(data).hexdigest()
    )
    assert returned == target
    assert sorted(p.name for p in target.iterdir()) == sorted(COLLECTION_FILES)
    assert load_collection(target).sha256 == load_collection(FIXTURE).sha256


def test_download_with_a_wrong_checksum_writes_nothing(tmp_path: Path) -> None:
    source = tmp_path / "collection.tar.gz"
    source.write_bytes(_archive(_fixture_members()))
    target = tmp_path / "data"
    with pytest.raises(PublicDataError, match=r"checksum .* nothing was written"):
        fetch_collection(target, url=source.as_uri(), sha256="0" * 64)
    assert not target.exists()


def test_download_takes_no_path_from_the_archive(tmp_path: Path) -> None:
    # A member that points outside the target directory is stored under its
    # plain file name or ignored; nothing is written anywhere else.
    members = _fixture_members()
    members["../../escape/CISI.ALL"] = members.pop("CISI.ALL")
    members["../outside.txt"] = b"must not be written"
    data = _archive(members)
    source = tmp_path / "collection.tar.gz"
    source.write_bytes(data)
    target = tmp_path / "nested" / "data"
    fetch_collection(target, url=source.as_uri(), sha256=None)
    assert sorted(p.name for p in target.iterdir()) == sorted(COLLECTION_FILES)
    assert not (tmp_path / "nested" / "outside.txt").exists()
    assert not (tmp_path / "escape").exists()
    written = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {"collection.tar.gz", *(f"nested/data/{n}" for n in COLLECTION_FILES)}


def test_download_reports_an_incomplete_or_unreadable_archive(tmp_path: Path) -> None:
    members = _fixture_members()
    del members["CISI.REL"]
    source = tmp_path / "collection.tar.gz"
    source.write_bytes(_archive(members))
    with pytest.raises(PublicDataError, match=r"does not hold CISI\.REL"):
        fetch_collection(tmp_path / "a", url=source.as_uri(), sha256=None)
    source.write_bytes(b"this is not an archive")
    with pytest.raises(PublicDataError, match="cannot be read"):
        fetch_collection(tmp_path / "b", url=source.as_uri(), sha256=None)
    with pytest.raises(PublicDataError, match=r"download of .* failed"):
        fetch_collection(tmp_path / "c", url=(tmp_path / "absent.tar.gz").as_uri(), sha256=None)
    assert not any((tmp_path / name).exists() for name in "abc")


def test_download_is_skipped_when_the_files_are_present(tmp_path: Path) -> None:
    # The address is unusable on purpose: a present collection must not be fetched again.
    assert fetch_collection(FIXTURE, url=(tmp_path / "absent").as_uri()) == FIXTURE


# ---------------------------------------------------------------- formulations


def test_content_terms_drop_stop_words_and_terms_the_collection_lacks() -> None:
    vocabulary = {"shelf", "order", "the", "loans"}
    assert content_terms("What is THE shelf order, and the Shelf life?", vocabulary) == [
        "order",
        "shelf",
    ]
    assert content_terms("", vocabulary) == []
    assert "the" in STOP_WORDS
    assert "shelf" not in STOP_WORDS


def test_formulations_are_distinct_halves_of_the_terms() -> None:
    terms = [f"t{i:02d}" for i in range(9)]
    made = formulations(terms, 16, np.random.default_rng(5))
    assert len(made) == 16
    assert len(set(made)) == 16
    for text in made:
        words = text.split()
        assert len(words) == 5  # half of nine, rounded up
        assert words == sorted(set(words))
        assert set(words) <= set(terms)
    # Deterministic for a seed, different for another.
    assert made == formulations(terms, 16, np.random.default_rng(5))
    assert made != formulations(terms, 16, np.random.default_rng(6))
    # Repeated terms count once; the order of the input does not matter.
    assert made == formulations([*reversed(terms), "t03"], 16, np.random.default_rng(5))


def test_formulations_use_at_least_three_terms() -> None:
    made = formulations(["a", "b", "c", "d"], 4, np.random.default_rng(1))
    assert sorted(made) == ["a b c", "a b d", "a c d", "b c d"]


def test_formulations_refuse_what_cannot_be_distinct() -> None:
    with pytest.raises(PublicDataError, match="do not allow 5 distinct formulations"):
        formulations(["a", "b", "c", "d"], 5, np.random.default_rng(1))
    with pytest.raises(PublicDataError, match="3 content terms"):
        formulations(["a", "b", "c"], 1, np.random.default_rng(1))


# ------------------------------------------------------------------ the replay


@pytest.fixture(scope="module")
def smoke_results() -> dict[str, object]:
    return run_public_replay(FIXTURE, smoke=True)


def test_smoke_replay_selects_the_needs_by_the_documented_rule(
    smoke_results: dict[str, object],
) -> None:
    results = smoke_results
    assert results["n_needs"] == 3
    assert results["selection"] == {
        "min_relevant": 6,
        "min_content_terms": 6,
        "skipped_few_relevant": 1,  # query 5 has two relevant documents
        "skipped_few_terms": 1,  # query 6 has two terms
    }
    collection = results["collection"]
    assert isinstance(collection, dict)
    assert collection["n_documents"] == 50
    assert collection["n_judged_queries"] == 5
    headline = results["headline"]
    assert isinstance(headline, list)
    assert [row["need"] for row in headline] == ["q1", "q2", "q3"]
    for row in headline:
        # Two relevant documents per query share no term with it: out of reach.
        assert row["truth"] == 14
        assert row["found_true"] <= row["discoverable"] <= 12
        assert row["true_recall_all"] <= row["true_recall_discoverable"] <= 1.0
        assert set(row["methods"]) == {"true"}
        default = row["methods"]["true"]["auto"]
        assert 0.0 < default["recall_low"] <= default["recall"] <= default["recall_high"] <= 1.0


def test_smoke_replay_has_partial_overlap(smoke_results: dict[str, object]) -> None:
    # The fixture must exercise estimation, not the trivial case of complete overlap.
    headline = smoke_results["headline"]
    assert isinstance(headline, list)
    assert any(row["found_true"] < row["discoverable"] for row in headline)
    assert any(row["methods"]["true"]["auto"]["recall"] < 0.999 for row in headline)


def test_smoke_replay_is_deterministic_and_strict_json(smoke_results: dict[str, object]) -> None:
    again = run_public_replay(FIXTURE, smoke=True)
    first = {k: v for k, v in smoke_results.items() if k != "elapsed_seconds"}
    second = {k: v for k, v in again.items() if k != "elapsed_seconds"}
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    other = run_public_replay(FIXTURE, smoke=True, seed=1)
    assert other["headline"] != smoke_results["headline"]


def test_smoke_replay_renders_every_block(smoke_results: dict[str, object]) -> None:
    results = dict(smoke_results)
    blocks = public_markdown(results)
    assert set(blocks) == {"headline", "aggregate", "stopping", "forecast"}
    assert "no entity resolution involved" in blocks["aggregate"]
    assert "entity-resolved" not in "".join(blocks.values())
    for text in blocks.values():
        assert "nan" not in text.lower().replace("n/a", "")
    results["environment"] = {
        "date_utc": "2026-01-01 00:00 UTC",
        "cpu": "test",
        "cpu_count": 1,
        "platform": "test",
        "python": "3",
        "numpy": "2",
        "scipy": "1",
        "missing_mass": "0",
    }
    text = render_public(results, "missing-mass bench public --smoke")
    assert text.startswith("# Replay on a public test collection\n")
    assert "Collection: CISI, 50 documents, 6 queries, relevance judgements for 5" in text
    assert "## Stopping rules" in text


def test_replay_refuses_a_collection_without_a_qualifying_query(tmp_path: Path) -> None:
    _write(tmp_path, _DOCS, _QUERIES, "1 1\n")
    with pytest.raises(PublicDataError, match="no query of the collection"):
        run_public_replay(tmp_path, smoke=True)
    with pytest.raises(PublicDataError, match="must be positive"):
        run_public_replay(FIXTURE, smoke=True, top_k=0)


# ---------------------------------------------------------------- command line


def test_bench_public_smoke_prints_the_report(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "public", "--smoke", "--data-dir", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    assert f"Generated by `missing-mass bench public --smoke --data-dir {FIXTURE}`" in out
    assert "## Headline: naive, estimated and true recall" in out
    assert "| q1 | 14 |" in out


def test_bench_public_writes_results_when_given_a_directory(tmp_path: Path) -> None:
    lines: list[str] = []
    out = run_benchmarks(
        "public", smoke=True, output_dir=tmp_path, data_dir=FIXTURE, log=lines.append
    )
    assert set(out) == {"public"}
    written = json.loads((tmp_path / "public" / "results.json").read_text(encoding="utf-8"))
    assert written["n_needs"] == 3
    assert written["smoke"] is True
    assert (tmp_path / "public" / "RESULTS.md").read_text(encoding="utf-8").startswith("# Replay")

    def finite(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, list):
            return all(finite(v) for v in value)
        return True

    assert finite(written)


def test_bench_public_without_data_fails_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", "public", "--smoke", "--data-dir", str(tmp_path / "absent")]) == 2
    captured = capsys.readouterr()
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("missing-mass: collection file ")
    assert "Traceback" not in captured.err


def test_data_options_are_refused_for_the_offline_studies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["bench", "sim", "--smoke", "--data-dir", str(FIXTURE)]) == 2
    assert "apply to 'bench public' only" in capsys.readouterr().err
    assert main(["bench", "all", "--smoke", "--download"]) == 2
    assert "apply to 'bench public' only" in capsys.readouterr().err
