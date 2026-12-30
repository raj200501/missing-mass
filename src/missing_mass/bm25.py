"""Okapi BM25 ranking over a small in-memory document collection.

The benchmark replays several query formulations of one information need
against a fixed corpus; each formulation is one "run" in the capture-recapture
sense.  A lexical ranker is used on purpose: different wordings of the same
need reach different documents, which is exactly the heterogeneity the recall
estimators have to cope with.

The index stores, for every term, the ids of the documents that contain it and
the precomputed score contribution of that term to each of those documents
(a postings list held in flat numpy arrays), so scoring a query is one
vectorised addition per distinct query term.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence, Set

import numpy as np

from missing_mass.core import FloatArray, IntArray

__all__ = ["BM25Index", "tokenize"]

# One or more Unicode letters or digits; the underscore is excluded from \w.
_TOKEN_PATTERN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lower-case alphanumeric tokens.

    A token is a maximal run of Unicode letters and digits; everything else
    (white space, punctuation, the underscore, symbols) separates tokens.  The
    text is lower-cased with :meth:`str.lower` and then brought to Unicode
    normalisation form NFC before splitting, so a letter written as a base
    letter plus a combining accent gives the same token as its precomposed
    form.  A combining mark without a precomposed form is not a letter and
    still separates tokens.

    No stemming, lemmatisation, stop-word removal or accent folding is applied:
    ``"roasters"`` and ``"roaster"`` are different terms, and ``"café"`` differs
    from ``"cafe"``.  This keeps the ranker fully transparent and makes
    vocabulary mismatch between a query and a document visible, which is the
    behaviour the benchmark wants to exercise.

    Parameters
    ----------
    text:
        Any string, including the empty string.

    Returns
    -------
    list of str
        Tokens in order of appearance, with repeats.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return _TOKEN_PATTERN.findall(_fold(text))


def _fold(text: str) -> str:
    """Lower-case ``text`` and compose it to NFC (a no-op for ASCII text)."""
    lowered = text.lower()
    return lowered if lowered.isascii() else unicodedata.normalize("NFC", lowered)


class BM25Index:
    """BM25 index over a fixed sequence of documents.

    The score of document ``d`` for a query is

    ``score(d) = sum_t idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))``

    where the sum runs over the *distinct* query terms ``t`` (a term repeated in
    the query counts once), ``tf(t, d)`` is the number of occurrences of ``t``
    in ``d``, ``|d|`` is the length of ``d`` in tokens, ``avgdl`` is the mean
    document length of the collection and

    ``idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))``

    with ``N`` documents in the collection and ``df(t)`` of them containing
    ``t``.  This is the non-negative variant of the Robertson-Sparck Jones
    weight: it is strictly positive for every term that occurs in the
    collection, so a document has a positive score if and only if it shares at
    least one term with the query.

    Parameters
    ----------
    documents:
        Document texts.  The position in the sequence is the document index
        reported by :meth:`search`.  Empty documents are allowed and can never
        be retrieved.
    k1:
        Term-frequency saturation, ``k1 >= 0``.  With ``k1 = 0`` the score
        ignores term frequency and document length.
    b:
        Strength of the length normalisation, ``0 <= b <= 1``.

    Raises
    ------
    TypeError
        If ``documents`` is a single string, is not iterable, has no defined
        order (a set or a mapping) or contains a non-string.
    ValueError
        If ``k1`` or ``b`` is outside its range or not finite.

    Notes
    -----
    Tokenisation is :func:`tokenize` for documents and queries alike.  Memory
    use is proportional to the number of distinct (term, document) pairs.

    The term weight is evaluated as
    ``idf * tf / (tf / (k1 + 1) + k1 / (k1 + 1) * norm)`` with
    ``norm = 1 - b + b * |d| / avgdl``.  This is the formula above divided
    through by ``k1 + 1``; no intermediate value grows with ``k1``, so the
    scores stay finite for every finite ``k1`` and tend to ``idf * tf / norm``
    as ``k1`` grows.
    """

    def __init__(self, documents: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        if isinstance(documents, (str, bytes)):
            raise TypeError("documents must be a sequence of strings, not a single string")
        if isinstance(documents, (Set, Mapping)):
            # The position of a document is its identifier, so the order has to be defined.
            raise TypeError(
                f"documents must be an ordered sequence of strings, got {type(documents).__name__}"
            )
        try:
            iterator = iter(documents)
        except TypeError:
            raise TypeError(
                f"documents must be a sequence of strings, got {type(documents).__name__}"
            ) from None
        k1 = _checked_parameter("k1", k1)
        b = _checked_parameter("b", b)
        if k1 < 0.0:
            raise ValueError(f"k1 must be non-negative, got {k1!r}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b!r}")
        self._k1 = k1
        self._b = b

        vocabulary: dict[str, int] = {}
        term_ids: list[int] = []
        doc_ids: list[int] = []
        frequencies: list[int] = []
        lengths: list[int] = []
        for doc_id, text in enumerate(iterator):
            if not isinstance(text, str):
                raise TypeError(
                    f"document {doc_id} must be a str, got {type(text).__name__}",
                )
            tokens = _TOKEN_PATTERN.findall(_fold(text))
            lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                term_ids.append(vocabulary.setdefault(term, len(vocabulary)))
                doc_ids.append(doc_id)
                frequencies.append(frequency)

        n_documents = len(lengths)
        n_terms = len(vocabulary)
        self._n_documents = n_documents
        self._vocabulary = vocabulary
        doc_lengths = np.asarray(lengths, dtype=np.float64)
        self._avg_length = float(doc_lengths.mean()) if n_documents else 0.0

        term_array = np.asarray(term_ids, dtype=np.int64)
        doc_array = np.asarray(doc_ids, dtype=np.int64)
        tf = np.asarray(frequencies, dtype=np.float64)

        # Group the postings by term.  The sort is stable and the postings were
        # produced in document order, so document ids increase within a term.
        order = np.argsort(term_array, kind="stable")
        term_array = term_array[order]
        doc_array = doc_array[order]
        tf = tf[order]

        posting_counts = np.bincount(term_array, minlength=n_terms)
        offsets = np.zeros(n_terms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(posting_counts)
        document_frequency = posting_counts.astype(np.float64)
        idf = np.log1p((n_documents - document_frequency + 0.5) / (document_frequency + 0.5))

        # A posting exists only for a document with at least one token, so the
        # mean length is positive whenever this expression is evaluated.
        if self._avg_length > 0.0:
            norm = 1.0 - b + b * doc_lengths[doc_array] / self._avg_length
        else:
            norm = np.ones_like(tf)
        # tf * (k1 + 1) / (tf + k1 * norm) with numerator and denominator divided
        # by k1 + 1; the textbook arrangement overflows for k1 near the largest float.
        contributions = idf[term_array] * tf / (tf / (k1 + 1.0) + (k1 / (k1 + 1.0)) * norm)

        self._offsets: IntArray = offsets
        self._posting_docs: IntArray = doc_array
        self._posting_scores: FloatArray = contributions
        self._doc_lengths: FloatArray = doc_lengths

    @property
    def n_documents(self) -> int:
        """Number of documents in the index, including empty ones."""
        return self._n_documents

    @property
    def avg_length(self) -> float:
        """Mean document length in tokens (``0.0`` for an empty index)."""
        return self._avg_length

    @property
    def k1(self) -> float:
        """Term-frequency saturation parameter."""
        return self._k1

    @property
    def b(self) -> float:
        """Length-normalisation parameter."""
        return self._b

    @property
    def n_terms(self) -> int:
        """Number of distinct terms in the collection."""
        return len(self._vocabulary)

    def score(self, query: str) -> FloatArray:
        """BM25 score of every document for ``query``.

        Parameters
        ----------
        query:
            Free text; tokenised with :func:`tokenize`.  Repeated terms count
            once and terms that do not occur in the collection contribute
            nothing.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_documents,)``.  All entries are zero for an
            empty query or a query made only of unknown terms.
        """
        scores = np.zeros(self._n_documents, dtype=np.float64)
        # Sorted so that the floating-point summation order, and with it the
        # exact scores and the tie structure, does not depend on query order.
        for term in sorted(set(tokenize(query))):
            term_id = self._vocabulary.get(term)
            if term_id is None:
                continue
            start = int(self._offsets[term_id])
            stop = int(self._offsets[term_id + 1])
            # Document ids are unique within one postings list.
            scores[self._posting_docs[start:stop]] += self._posting_scores[start:stop]
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return the best-scoring documents for ``query``.

        Parameters
        ----------
        query:
            Free text; see :meth:`score`.
        top_k:
            Maximum number of results.  Zero or a negative value gives an
            empty list.

        Returns
        -------
        list of (int, float)
            ``(document index, score)`` pairs sorted by decreasing score and,
            among equal scores, by increasing document index, so the ranking is
            fully deterministic.  Only documents with a strictly positive score
            are returned, hence the list can be shorter than ``top_k``.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
        if top_k <= 0 or self._n_documents == 0:
            return []
        scores = self.score(query)
        candidates = np.flatnonzero(scores > 0.0)
        if candidates.size == 0:
            return []
        candidate_scores = scores[candidates]
        # lexsort uses the last key as the primary key.
        order = np.lexsort((candidates, -candidate_scores))[: int(top_k)]
        return [(int(candidates[i]), float(candidate_scores[i])) for i in order]


def _checked_parameter(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got an integer too large for a float") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result
