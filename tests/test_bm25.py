"""Tests for the BM25 index."""

from __future__ import annotations

import math
import sys
import time
from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass.bm25 import BM25Index, tokenize


def reference_scores(documents: list[str], query: str, k1: float, b: float) -> list[float]:
    """Straightforward BM25, one document and one term at a time."""
    tokenised = [tokenize(text) for text in documents]
    n = len(tokenised)
    if n == 0:
        return []
    avg_len = sum(len(tokens) for tokens in tokenised) / n
    scores = []
    for tokens in tokenised:
        counts = Counter(tokens)
        total = 0.0
        for term in sorted(set(tokenize(query))):
            df = sum(1 for other in tokenised if term in other)
            tf = counts.get(term, 0)
            if df == 0 or tf == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            total += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * len(tokens) / avg_len))
        scores.append(total)
    return scores


class TestTokenize:
    def test_lower_case_and_punctuation(self) -> None:
        assert tokenize("Halvorsen Robotics, Inc. (est. 2016)") == [
            "halvorsen",
            "robotics",
            "inc",
            "est",
            "2016",
        ]

    def test_unicode_letters_and_underscore(self) -> None:
        assert tokenize("Café_Zürich Ελληνικά 東京 no-stem") == [
            "café",
            "zürich",
            "ελληνικά",
            "東京",
            "no",
            "stem",
        ]

    def test_no_stemming(self) -> None:
        assert tokenize("roaster roasters roasting") == ["roaster", "roasters", "roasting"]

    def test_empty_and_symbols_only(self) -> None:
        assert tokenize("") == []
        assert tokenize(" \t\n -- !!! ___ ") == []

    def test_rejects_non_string(self) -> None:
        with pytest.raises(TypeError):
            tokenize(None)  # type: ignore[arg-type]

    def test_composed_and_decomposed_accents_give_the_same_token(self) -> None:
        # "e" followed by U+0301 (combining acute accent) is the same text as U+00E9.
        assert tokenize("cafe\u0301 CAFE\u0301 caf\u00e9 CAF\u00c9") == ["caf\u00e9"] * 4
        assert tokenize("cafe\u0301") != tokenize("cafe")
        index = BM25Index(["Cafe\u0301 Zu\u0308rich", "cafe zurich"])
        assert [doc for doc, _ in index.search("caf\u00e9 z\u00fcrich")] == [0]
        assert [doc for doc, _ in index.search("CAFE ZURICH")] == [1]


class TestHandWorkedExample:
    """Three documents, default parameters k1 = 1.2 and b = 0.75.

    d0 = "coffee roasters roast coffee"   length 4, tf(coffee) = 2
    d1 = "bicycle makers build bicycles"  length 4
    d2 = "coffee shop"                    length 2, tf(coffee) = 1, tf(shop) = 1

    N = 3, avgdl = (4 + 4 + 2) / 3 = 10 / 3.

    idf(coffee): df = 2, ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1 + 0.6) = ln 1.6
    idf(shop):   df = 1, ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 5/3) = ln(8/3)

    Length normalisation 1 - b + b * |d| / avgdl:
      d0: 0.25 + 0.75 * 4 / (10/3) = 0.25 + 0.9   = 1.15
      d2: 0.25 + 0.75 * 2 / (10/3) = 0.25 + 0.45  = 0.70

    Query "coffee":
      d0: ln 1.6 * 2 * 2.2 / (2 + 1.2 * 1.15) = ln 1.6 * 4.4 / 3.38
      d2: ln 1.6 * 1 * 2.2 / (1 + 1.2 * 0.70) = ln 1.6 * 2.2 / 1.84
      d1: 0

    Query "coffee shop" adds to d2: ln(8/3) * 2.2 / 1.84.
    """

    documents = (
        "coffee roasters roast coffee",
        "bicycle makers build bicycles",
        "coffee shop",
    )

    def test_statistics(self) -> None:
        index = BM25Index(self.documents)
        assert index.n_documents == 3
        assert index.avg_length == pytest.approx(10.0 / 3.0)
        assert index.n_terms == 8

    def test_single_term(self) -> None:
        index = BM25Index(self.documents)
        scores = index.score("coffee")
        d0 = math.log(1.6) * 4.4 / 3.38
        d2 = math.log(1.6) * 2.2 / 1.84
        assert scores.tolist() == pytest.approx([d0, 0.0, d2])
        assert d0 == pytest.approx(0.611840, abs=1e-6)
        assert d2 == pytest.approx(0.561961, abs=1e-6)
        result = index.search("coffee")
        assert [doc for doc, _ in result] == [0, 2]
        assert [value for _, value in result] == pytest.approx([d0, d2])

    def test_two_terms_change_the_order(self) -> None:
        index = BM25Index(self.documents)
        d0 = math.log(1.6) * 4.4 / 3.38
        d2 = math.log(1.6) * 2.2 / 1.84 + math.log(8.0 / 3.0) * 2.2 / 1.84
        result = index.search("coffee shop")
        assert [doc for doc, _ in result] == [2, 0]
        assert result[0][1] == pytest.approx(d2)
        assert result[1][1] == pytest.approx(d0)

    def test_repeated_query_terms_count_once(self) -> None:
        index = BM25Index(self.documents)
        np.testing.assert_array_equal(index.score("coffee"), index.score("Coffee, coffee COFFEE"))

    def test_k1_zero_reduces_to_idf(self) -> None:
        index = BM25Index(self.documents, k1=0.0)
        assert index.score("coffee").tolist() == pytest.approx([math.log(1.6), 0.0, math.log(1.6)])

    def test_b_zero_removes_length_normalisation(self) -> None:
        index = BM25Index(self.documents, b=0.0)
        assert index.score("coffee").tolist() == pytest.approx(
            [math.log(1.6) * 4.4 / 3.2, 0.0, math.log(1.6) * 2.2 / 2.2]
        )


WORDS = ["coffee", "roaster", "bicycle", "map", "robot", "book", "garden", "games", "2016", "été"]
document_strategy = st.lists(st.sampled_from(WORDS), min_size=0, max_size=12).map(" ".join)


class TestAgainstReference:
    @settings(max_examples=150, deadline=None)
    @given(
        documents=st.lists(document_strategy, min_size=0, max_size=12),
        query=st.lists(st.sampled_from([*WORDS, "unknown"]), min_size=0, max_size=6).map(" ".join),
        k1=st.floats(min_value=0.0, max_value=3.0),
        b=st.floats(min_value=0.0, max_value=1.0),
        top_k=st.integers(min_value=-1, max_value=15),
    )
    def test_scores_and_ranking(
        self, documents: list[str], query: str, k1: float, b: float, top_k: int
    ) -> None:
        index = BM25Index(documents, k1=k1, b=b)
        expected = reference_scores(documents, query, k1, b)
        scores = index.score(query)
        assert scores.shape == (len(documents),)
        np.testing.assert_allclose(scores, expected, rtol=1e-12, atol=1e-12)

        result = index.search(query, top_k)
        assert len(result) == max(0, min(top_k, sum(1 for s in scores if s > 0.0)))
        ranked = sorted(
            ((i, float(s)) for i, s in enumerate(scores) if s > 0.0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        assert result == ranked[: max(top_k, 0)]

    @settings(max_examples=50, deadline=None)
    @given(documents=st.lists(st.text(max_size=30), max_size=8), query=st.text(max_size=30))
    def test_arbitrary_text_never_fails(self, documents: list[str], query: str) -> None:
        index = BM25Index(documents)
        scores = index.score(query)
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0)
        np.testing.assert_allclose(
            scores, reference_scores(documents, query, 1.2, 0.75), rtol=1e-12, atol=1e-12
        )


class TestTies:
    def test_identical_documents_rank_by_index(self) -> None:
        index = BM25Index(["map maker", "coffee", "map maker", "map maker", "bicycle"])
        result = index.search("map maker", top_k=10)
        assert [doc for doc, _ in result] == [0, 2, 3]
        assert result[0][1] == result[1][1] == result[2][1]

    def test_top_k_cuts_inside_a_tie(self) -> None:
        index = BM25Index(["robot"] * 7)
        assert [doc for doc, _ in index.search("robot", top_k=3)] == [0, 1, 2]

    def test_query_term_order_does_not_change_scores(self) -> None:
        documents = ["urban farm tools", "farm tools and maps", "urban maps", "tools"]
        index = BM25Index(documents)
        np.testing.assert_array_equal(
            index.score("urban farm tools maps"), index.score("maps tools farm urban")
        )
        assert index.search("urban farm tools maps") == index.search("maps tools farm urban")


class TestEdgeCases:
    def test_empty_index(self) -> None:
        index = BM25Index([])
        assert index.n_documents == 0
        assert index.avg_length == 0.0
        assert index.score("anything").shape == (0,)
        assert index.search("anything") == []

    def test_only_empty_documents(self) -> None:
        index = BM25Index(["", "  ", "!!!"])
        assert index.n_documents == 3
        assert index.avg_length == 0.0
        assert index.score("coffee").tolist() == [0.0, 0.0, 0.0]
        assert index.search("coffee") == []

    def test_empty_query_and_unknown_terms(self) -> None:
        index = BM25Index(["coffee roaster", "bicycle maker"])
        assert index.search("") == []
        assert index.search("?!") == []
        assert index.search("violin") == []
        assert index.score("violin").tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("top_k", [0, -1, -100])
    def test_non_positive_top_k(self, top_k: int) -> None:
        assert BM25Index(["coffee"]).search("coffee", top_k=top_k) == []

    def test_top_k_larger_than_collection(self) -> None:
        index = BM25Index(["coffee", "tea", "coffee beans"])
        assert [doc for doc, _ in index.search("coffee", top_k=10**9)] == [0, 2]

    def test_term_in_every_document_still_scores(self) -> None:
        index = BM25Index(["coffee", "coffee", "coffee"])
        assert all(score > 0.0 for _, score in index.search("coffee"))

    def test_single_document(self) -> None:
        index = BM25Index(["one book"])
        result = index.search("book")
        assert [doc for doc, _ in result] == [0]
        assert result[0][1] == pytest.approx(math.log(1.0 + 0.5 / 1.5))

    def test_accepts_tuple_and_iterator(self) -> None:
        assert BM25Index(("a b", "b c")).n_documents == 2
        lazy = BM25Index(text for text in ["a b", "b c", ""])  # type: ignore[arg-type]
        assert lazy.n_documents == 3
        assert lazy.search("c") == BM25Index(["a b", "b c", ""]).search("c")

    @pytest.mark.parametrize(
        ("k1", "b"), [(-0.1, 0.5), (1.2, -0.01), (1.2, 1.01), (math.nan, 0.5), (1.2, math.inf)]
    )
    def test_invalid_parameters(self, k1: float, b: float) -> None:
        with pytest.raises(ValueError, match="must be"):
            BM25Index(["coffee"], k1=k1, b=b)

    def test_invalid_types(self) -> None:
        with pytest.raises(TypeError):
            BM25Index("a single string")
        with pytest.raises(TypeError):
            BM25Index(["ok", 3])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            BM25Index(["ok"], k1="1.2")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            BM25Index(["ok"]).search("ok", top_k=1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            BM25Index(["ok"]).score(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("k1", [1e300, 1.7e308, sys.float_info.max])
    @pytest.mark.parametrize("b", [0.0, 0.75, 1.0])
    def test_extreme_k1_stays_finite(self, k1: float, b: float) -> None:
        # As k1 grows the term weight tends to idf * tf / (1 - b + b * |d| / avgdl);
        # the textbook arrangement tf * (k1 + 1) / (tf + k1 * norm) overflows instead.
        documents = ["coffee coffee roaster", "tea", "coffee " * 500]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            index = BM25Index(documents, k1=k1, b=b)
            scores = index.score("coffee")
        avg_len = (3 + 1 + 500) / 3
        idf = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
        expected = [
            idf * 2 / (1.0 - b + b * 3 / avg_len),
            0.0,
            idf * 500 / (1.0 - b + b * 500 / avg_len),
        ]
        assert scores.tolist() == pytest.approx(expected, rel=1e-9)
        # 500 / norm(d2) exceeds 2 / norm(d0) for every b: at b = 1 it is avgdl against 2/3 avgdl.
        assert [doc for doc, _ in index.search("coffee")] == [2, 0]

    def test_integer_too_large_for_a_float_is_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="k1 must be finite"):
            BM25Index(["coffee"], k1=10**400)
        with pytest.raises(ValueError, match="b must be finite"):
            BM25Index(["coffee"], b=10**400)

    def test_documents_need_a_defined_order(self) -> None:
        for unordered in ({"coffee", "tea"}, frozenset({"coffee"}), {"coffee": 1}):
            with pytest.raises(TypeError, match="ordered sequence"):
                BM25Index(unordered)  # type: ignore[arg-type]
        for not_iterable in (None, 5, 2.5):
            with pytest.raises(TypeError, match="sequence of strings"):
                BM25Index(not_iterable)  # type: ignore[arg-type]
        assert BM25Index(np.array(["coffee roaster", "tea"])).n_documents == 2  # type: ignore[arg-type]

    def test_very_long_document_and_query(self) -> None:
        index = BM25Index(["coffee " * 50_000, "tea"])
        result = index.search("coffee " * 10_000 + "tea", top_k=2)
        assert {doc for doc, _ in result} == {0, 1}
        assert all(math.isfinite(score) for _, score in result)


def test_speed_on_twenty_thousand_documents() -> None:
    rng = np.random.default_rng(7)
    vocabulary = np.array([f"w{i}" for i in range(3000)])
    weights = 1.0 / np.arange(1, 3001)
    weights /= weights.sum()
    documents = [
        " ".join(rng.choice(vocabulary, size=int(rng.integers(15, 80)), p=weights))
        for _ in range(20_000)
    ]
    start = time.perf_counter()
    index = BM25Index(documents)
    build_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(20):
        result = index.search("w0 w5 w40 w300 w2999", top_k=200)
    query_seconds = (time.perf_counter() - start) / 20
    assert len(result) == 200
    # Generous limits so the test is stable on a loaded machine; the typical
    # figures are about one second and a few milliseconds.
    assert build_seconds < 10.0
    assert query_seconds < 0.25
