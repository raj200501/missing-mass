"""Replay on a public test collection with human relevance judgements.

The synthetic replay of :mod:`missing_mass.bench.replay` knows its ground truth
because it generated it.  This module repeats the experiment on CISI, a classic
retrieval test collection distributed by the Information Retrieval Group of
the University of Glasgow: 1,460 abstracts from information science, 112
queries and human relevance judgements for 76 of them.  The collection is not
part of this repository; :func:`fetch_collection` downloads it and verifies a
pinned checksum, and every function here works on any directory that holds the
three files ``CISI.ALL``, ``CISI.QRY`` and ``CISI.REL`` in the SMART format.

How the collection becomes an entity-discovery problem
------------------------------------------------------
*Entity*: a document, identified by its number in the collection.  There is no
entity resolution to get wrong, so the results isolate the estimators.

*Information need*: a judged query with at least 30 relevant documents and at
least 8 distinct content terms (terms that are not stop words and occur in the
collection).  The judged-relevant documents are the ground truth.

*Pass*: one *formulation* of the query, a random half of its content terms,
run through BM25.  The pass evaluates the top 100 documents and returns the
ones judged relevant, which stands in for the match-condition check of an
entity-discovery system.  Sixteen distinct formulations per need form the
pool; they differ in which aspects of the need they mention, as rephrasings
of a request do.

As in the synthetic replay, two references bracket the recall the estimators
aim at: found over the relevant documents that any formulation of the pool
returns (``discoverable``, an upper bound on recall) and found over all judged
relevant documents (``all``, a lower bound).  The judgements themselves are
incomplete, as in every pooled test collection; documents that nobody judged
count as not relevant.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from missing_mass.bench.corpus import PassResult
from missing_mass.bench.replay import (
    LEVEL,
    METHODS_COMPARED,
    _aggregate,
    _aggregate_block,
    _case,
    _forecast,
    _forecast_block,
    _interval_text,
    _Need,
    _p,
    _stopping,
    _stopping_block,
    _table,
)
from missing_mass.bm25 import BM25Index, tokenize
from missing_mass.core import MissingMassError
from missing_mass.records import Record, Run

__all__ = [
    "CISI_SHA256",
    "CISI_URL",
    "COLLECTION_FILES",
    "STOP_WORDS",
    "Collection",
    "PublicDataError",
    "content_terms",
    "fetch_collection",
    "formulations",
    "load_collection",
    "public_markdown",
    "run_public_replay",
]

#: Where the collection is published.
CISI_URL = "https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/cisi.tar.gz"

#: SHA-256 of the archive at :data:`CISI_URL` that the committed results used.
CISI_SHA256 = "bddb284e19369d153dad90770ae897e19221b0bc50e1329b5a702aa56f5e8483"

#: The three files of the collection that are read.
COLLECTION_FILES: tuple[str, ...] = ("CISI.ALL", "CISI.QRY", "CISI.REL")

_MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
_MAX_MEMBER_BYTES = 64 * 1024 * 1024

_STOP_WORD_TEXT = """
a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each
either few for from further had has have having he her here hers him his how i if in
into is it its itself just many may me might more most much must my no nor not of off
on once one only or other our ours out over own same shall she should so some such
than that the their theirs them then there these they this those through to too under
until up upon us very was we were what when where which while who whom why will with
within without would you your yours
"""

#: Function words that are never used as query terms.
STOP_WORDS: frozenset[str] = frozenset(_STOP_WORD_TEXT.split())


class PublicDataError(MissingMassError, ValueError):
    """The collection files are missing, damaged or not in the expected format."""


@dataclass(frozen=True)
class Collection:
    """A retrieval test collection: documents, queries and relevance judgements.

    Attributes
    ----------
    documents:
        Text of every document (title and body), keyed by document number.
    queries:
        Text of every query, keyed by query number.
    relevant:
        For every judged query, the numbers of the documents judged relevant.
    sha256:
        SHA-256 over the three source files in the order of
        :data:`COLLECTION_FILES`; identifies the data a result was computed on.
    """

    documents: Mapping[int, str]
    queries: Mapping[int, str]
    relevant: Mapping[int, frozenset[int]]
    sha256: str


# --------------------------------------------------------------------- loading


def _parse_smart(text: str, source: str) -> dict[int, dict[str, str]]:
    """Parse a file in the SMART format into ``{number: {field letter: text}}``.

    A record starts with ``.I <number>``; a line that consists of a dot and one
    capital letter starts a field; every other line belongs to the open field.
    """
    records: dict[int, dict[str, list[str]]] = {}
    current: dict[str, list[str]] | None = None
    field: list[str] | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if line.startswith(".I"):
            parts = line.split()
            if len(parts) != 2 or parts[0] != ".I" or not parts[1].isdigit():
                raise PublicDataError(f"{source}, line {number}: malformed record header")
            key = int(parts[1])
            if key in records:
                raise PublicDataError(f"{source}, line {number}: record {key} appears twice")
            current = records[key] = {}
            field = None
        elif len(line) == 2 and line[0] == "." and line[1].isalpha() and line[1].isupper():
            if current is None:
                raise PublicDataError(f"{source}, line {number}: field before the first record")
            field = current.setdefault(line[1], [])
        elif field is not None:
            field.append(line)
        elif line.strip():
            raise PublicDataError(f"{source}, line {number}: text outside a field")
    return {
        key: {letter: "\n".join(lines).strip() for letter, lines in fields.items()}
        for key, fields in records.items()
    }


def _parse_judgements(text: str, source: str) -> dict[int, set[int]]:
    """Parse relevance judgements: query number and document number per line."""
    relevant: dict[int, set[int]] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        parts = raw.split()
        if not parts:
            continue
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise PublicDataError(f"{source}, line {number}: malformed relevance judgement")
        relevant.setdefault(int(parts[0]), set()).add(int(parts[1]))
    return relevant


def load_collection(directory: str | os.PathLike[str]) -> Collection:
    """Read a collection from the three SMART files in ``directory``.

    Raises
    ------
    PublicDataError
        If a file is missing or malformed, or if a judgement refers to a query
        or a document that does not exist.
    """
    base = Path(directory)
    digest = hashlib.sha256()
    texts: dict[str, str] = {}
    for name in COLLECTION_FILES:
        path = base / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise PublicDataError(
                f"collection file {path} cannot be read ({exc.strerror or exc}); "
                "run 'missing-mass bench public --download' or see bench/README.md"
            ) from None
        digest.update(data)
        # The files are ASCII with an occasional stray byte; Latin-1 decodes anything.
        texts[name] = data.decode("latin-1")
    documents = {
        key: "\n".join(part for part in (fields.get("T", ""), fields.get("W", "")) if part)
        for key, fields in _parse_smart(texts["CISI.ALL"], "CISI.ALL").items()
    }
    queries = {
        key: "\n".join(part for part in (fields.get("T", ""), fields.get("W", "")) if part)
        for key, fields in _parse_smart(texts["CISI.QRY"], "CISI.QRY").items()
    }
    if not documents:
        raise PublicDataError("CISI.ALL holds no documents")
    relevant: dict[int, frozenset[int]] = {}
    for query, docs in sorted(_parse_judgements(texts["CISI.REL"], "CISI.REL").items()):
        if query not in queries:
            raise PublicDataError(f"CISI.REL judges query {query}, which CISI.QRY does not hold")
        unknown = sorted(docs - documents.keys())
        if unknown:
            raise PublicDataError(
                f"CISI.REL judges document {unknown[0]} for query {query}, "
                "which CISI.ALL does not hold"
            )
        relevant[query] = frozenset(docs)
    return Collection(documents, queries, relevant, digest.hexdigest())


def fetch_collection(
    directory: str | os.PathLike[str],
    *,
    url: str = CISI_URL,
    sha256: str | None = CISI_SHA256,
    timeout: float = 60.0,
) -> Path:
    """Download the collection into ``directory`` unless it is already there.

    The archive is checked against ``sha256`` before anything is written, and
    only the three files of :data:`COLLECTION_FILES` are taken from it, under
    those fixed names, so a path inside the archive cannot reach outside
    ``directory``.

    Returns
    -------
    pathlib.Path
        ``directory``.

    Raises
    ------
    PublicDataError
        If the download fails, the checksum differs or a file is missing from
        the archive.
    """
    base = Path(directory)
    if all((base / name).is_file() for name in COLLECTION_FILES):
        return base
    request = urllib.request.Request(url, headers={"User-Agent": "missing-mass-bench"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            archive = response.read(_MAX_ARCHIVE_BYTES + 1)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise PublicDataError(f"download of {url} failed: {exc}") from None
    if len(archive) > _MAX_ARCHIVE_BYTES:
        raise PublicDataError(f"download of {url} is larger than expected; nothing was written")
    found = hashlib.sha256(archive).hexdigest()
    if sha256 is not None and found != sha256:
        raise PublicDataError(
            f"checksum of {url} is {found}, expected {sha256}; nothing was written"
        )
    members: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
            for member in tar:
                name = PurePosixPath(member.name).name
                if not member.isfile() or name not in COLLECTION_FILES or name in members:
                    continue
                if member.size > _MAX_MEMBER_BYTES:
                    raise PublicDataError(f"{name} in the archive is larger than expected")
                handle = tar.extractfile(member)
                if handle is not None:
                    members[name] = handle.read()
    except tarfile.TarError as exc:
        raise PublicDataError(f"the archive at {url} cannot be read: {exc}") from None
    missing = [name for name in COLLECTION_FILES if name not in members]
    if missing:
        raise PublicDataError(f"the archive at {url} does not hold {', '.join(missing)}")
    base.mkdir(parents=True, exist_ok=True)
    for name, data in members.items():
        (base / name).write_bytes(data)
    return base


# ---------------------------------------------------------------------- passes


def content_terms(query: str, vocabulary: frozenset[str] | set[str]) -> list[str]:
    """Distinct terms of ``query`` that can retrieve something, in sorted order.

    A term qualifies when it is not in :data:`STOP_WORDS` and occurs in
    ``vocabulary``, the set of terms of the document collection.
    """
    return sorted({t for t in tokenize(query) if t not in STOP_WORDS and t in vocabulary})


def formulations(terms: Sequence[str], n: int, rng: np.random.Generator) -> list[str]:
    """``n`` distinct query formulations, each a random half of ``terms``.

    A formulation holds ``max(3, ceil(len(terms) / 2))`` terms, drawn without
    replacement and written in sorted order.  No two formulations are the
    same set of terms: identical passes overlap completely and carry no
    information about what is missing.

    Raises
    ------
    PublicDataError
        If ``terms`` has fewer than four distinct terms or does not allow
        ``n`` distinct formulations.
    """
    distinct = sorted(set(terms))
    size = max(3, (len(distinct) + 1) // 2)
    if len(distinct) < 4 or math.comb(len(distinct), size) < n:
        raise PublicDataError(
            f"{len(distinct)} content terms do not allow {n} distinct formulations"
        )
    seen: set[tuple[int, ...]] = set()
    out: list[str] = []
    while len(out) < n:
        chosen = tuple(sorted(int(i) for i in rng.choice(len(distinct), size=size, replace=False)))
        if chosen in seen:
            continue
        seen.add(chosen)
        out.append(" ".join(distinct[i] for i in chosen))
    return out


def _entity_id(document: int) -> str:
    return f"doc{document}"


def _run_pass(
    index: BM25Index,
    doc_numbers: Sequence[int],
    relevant: frozenset[int],
    query: str,
    top_k: int,
    run_id: str,
) -> PassResult:
    """Top ``top_k`` documents for ``query``, reduced to the ones judged relevant."""
    hits = index.search(query, top_k)
    matched = [doc_numbers[i] for i, _ in hits if doc_numbers[i] in relevant]
    ids = tuple(_entity_id(d) for d in matched)
    run = Run(run_id, tuple(Record(id=e) for e in ids), float(len(hits)))
    return PassResult(run, ids, len(hits), len(matched))


@dataclass(frozen=True)
class _Settings:
    min_relevant: int
    min_terms: int
    pool: int
    top_k: int
    ks: tuple[int, ...]
    draws: int
    max_passes: int
    headline_k: int


_FULL = _Settings(30, 8, 16, 100, (2, 3, 4, 6, 8), 10, 8, 4)
_SMOKE = _Settings(6, 6, 6, 6, (2, 3), 2, 4, 3)


def _collect(
    collection: Collection, settings: _Settings, top_k: int, seed: int
) -> tuple[list[_Need], dict[str, Any]]:
    doc_numbers = sorted(collection.documents)
    index = BM25Index([collection.documents[d] for d in doc_numbers])
    vocabulary = frozenset(t for d in doc_numbers for t in tokenize(collection.documents[d]))
    needs: list[_Need] = []
    skipped = {"few_relevant": 0, "few_terms": 0}
    for query in sorted(collection.relevant):
        relevant = collection.relevant[query]
        if len(relevant) < settings.min_relevant:
            skipped["few_relevant"] += 1
            continue
        terms = content_terms(collection.queries[query], vocabulary)
        if len(terms) < settings.min_terms:
            skipped["few_terms"] += 1
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, query]))
        passes = tuple(
            _run_pass(index, doc_numbers, relevant, text, top_k, f"pass{i + 1}")
            for i, text in enumerate(formulations(terms, settings.pool, rng))
        )
        universe = frozenset(e for p in passes for e in p.entity_ids)
        if not universe:
            continue
        needs.append(_Need(f"q{query}", len(relevant), universe, passes))
    return needs, skipped


def _public_case(need: _Need, passes: Sequence[PassResult]) -> dict[str, Any]:
    """One evaluation case; identities are exact, so one identity variant suffices."""
    return _case(need, passes, METHODS_COMPARED, identities=("true",))


def run_public_replay(
    data_dir: str | os.PathLike[str],
    *,
    smoke: bool = False,
    seed: int = 20260203,
    top_k: int | None = None,
    draws: int | None = None,
) -> dict[str, Any]:
    """Run the replay on the collection in ``data_dir``; return a JSON-ready dictionary.

    Parameters
    ----------
    data_dir:
        Directory with ``CISI.ALL``, ``CISI.QRY`` and ``CISI.REL``.
    smoke:
        Use the thresholds meant for the small collection of the test suite.
    seed:
        Seed of the formulations and of the random subsets of passes.
    top_k:
        Documents evaluated per pass (default 100; 6 with ``smoke``).
    draws:
        Random subsets of the pool per need and number of passes (default 10;
        2 with ``smoke``).

    Raises
    ------
    PublicDataError
        If the collection cannot be read or no query qualifies as a need.
    """
    started = time.perf_counter()
    settings = _SMOKE if smoke else _FULL
    depth = settings.top_k if top_k is None else top_k
    n_draws = settings.draws if draws is None else draws
    if depth < 1 or n_draws < 1:
        raise PublicDataError("top_k and draws must be positive")
    collection = load_collection(data_dir)
    needs, skipped = _collect(collection, settings, depth, seed)
    if not needs:
        raise PublicDataError(
            f"no query of the collection in {data_dir} has at least {settings.min_relevant} "
            f"relevant documents and {settings.min_terms} content terms"
        )
    headline = [_public_case(n, n.passes[: settings.headline_k]) for n in needs]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))
    cases: list[dict[str, Any]] = []
    for need in needs:
        for k in settings.ks:
            for _ in range(n_draws):
                chosen = rng.choice(len(need.passes), size=k, replace=False)
                cases.append(_public_case(need, [need.passes[int(i)] for i in chosen]))
    return {
        "seed": seed,
        "level": LEVEL,
        "top_k": depth,
        "collection": {
            "name": "CISI",
            "url": CISI_URL,
            "sha256": collection.sha256,
            "n_documents": len(collection.documents),
            "n_queries": len(collection.queries),
            "n_judged_queries": len(collection.relevant),
        },
        "selection": {
            "min_relevant": settings.min_relevant,
            "min_content_terms": settings.min_terms,
            "skipped_few_relevant": skipped["few_relevant"],
            "skipped_few_terms": skipped["few_terms"],
        },
        "n_needs": len(needs),
        "formulations_per_need": settings.pool,
        "headline_k": settings.headline_k,
        "headline": headline,
        "draws": n_draws,
        "aggregate": {"true": _aggregate(cases, METHODS_COMPARED, "true")},
        "stopping": _stopping(needs, settings.max_passes),
        "forecast": _forecast(needs, settings.max_passes),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }


# ------------------------------------------------------------------- reporting


def _headline_block(results: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    hits = {"auto": [0, 0, 0, 0], "chao2": [0, 0, 0, 0]}
    for row in results["headline"]:
        methods = row["methods"]["true"]
        disc, full = row["true_recall_discoverable"], row["true_recall_all"]
        for name, counts in hits.items():
            m = methods.get(name)
            if m is None:
                continue
            counts[0] += m["recall_low"] <= disc <= m["recall_high"]
            counts[1] += m["recall_low"] <= full <= m["recall_high"]
            counts[2] += m["recall_low"] > disc
            counts[3] += m["recall_high"] < full
        chapman = methods.get("chapman")
        rows.append(
            [
                row["need"],
                str(row["truth"]),
                str(row["discoverable"]),
                str(row["found_true"]),
                "100%",
                _p(chapman["recall"]) if chapman else "n/a",
                _interval_text(methods.get("chao2")),
                _interval_text(methods.get("auto")),
                _p(disc),
                _p(full),
            ]
        )
    n = len(results["headline"])
    columns = (
        "query",
        "judged relevant",
        "discoverable",
        "found",
        "naive recall",
        "Chapman recall",
        "Chao2 recall (95% interval)",
        "default estimate of recall (95% interval)",
        "true recall, discoverable",
        "true recall, all",
    )
    text = (
        f"First {results['headline_k']} formulations of each query as the passes (BM25, top "
        f"{results['top_k']} documents per pass). 'discoverable' is the number of relevant "
        f"documents returned by at least one of the {results['formulations_per_need']} "
        "formulations in the pool; naive recall is found over the union of the passes, 100% by "
        "construction. The true recall over what passes of this kind can reach lies between "
        "the last two columns. The interval of the default estimator contains the discoverable "
        f"figure for {hits['auto'][0]} of {n} queries and the all-documents figure for "
        f"{hits['auto'][1]}; it lies entirely above both for {hits['auto'][2]} and entirely "
        f"below both for {hits['auto'][3]}. For Chao2 the four counts are {hits['chao2'][0]}, "
        f"{hits['chao2'][1]}, {hits['chao2'][2]} and {hits['chao2'][3]}."
    )
    return "\n".join([text, "", *_table(columns, rows)])


def public_markdown(results: dict[str, Any]) -> dict[str, str]:
    """Markdown tables of the public-collection replay, keyed by block name."""
    blocks = {
        "headline": _headline_block(results),
        "aggregate": _aggregate_block(
            results,
            "true",
            source="documents identified by their number in the collection (no entity "
            "resolution involved)",
        ),
        "stopping": _stopping_block(results, runs="runs"),
    }
    if results["forecast"].get("cases"):
        blocks["forecast"] = _forecast_block(results, runs="documents identified by number")
    return blocks
