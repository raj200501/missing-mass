"""Entity resolution: from raw records to a capture history.

Capture-recapture estimators need to know when two runs returned *the same
entity*.  Retrieval systems rarely agree on spelling, so this module links
records through a list of pluggable normalisers and an optional fuzzy name
comparison, and reports every link it made or refused.

Model
-----
Records are first reduced to *signatures*: the tuple of caller id, registered
domain, normalised name, normalised location and the keys of every normaliser.
Identical signatures are one node.  Nodes are sorted by content, so nothing
that follows depends on the position of a record in a run or on the order of
the runs.  A union-find structure then merges nodes in three stages:

1. **Exact links.**  Nodes that share a key of the same normaliser are linked,
   strong normalisers first, keys in lexicographic order.
2. **Fuzzy links.**  Distinct normalised names ``a`` and ``b`` are linked when
   their Levenshtein distance ``d`` satisfies
   ``d <= floor((1 - threshold) * max(len(a), len(b)))``, which is the integer
   form of ``1 - d / max(len(a), len(b)) >= threshold``.  Pairs are processed in
   decreasing similarity, ties broken lexicographically on the two names, so
   the links made at a threshold are a prefix of the links made at any lower
   threshold.  Only names that share a blocking key are compared.
3. **Veto.**  A link is refused when the two clusters carry different caller
   ids, or carry registered domains with no domain in common.  The only
   exception is that clusters with the *same* caller id are always merged: the
   caller's id is the strongest statement of identity available.  When a key
   is shared by several clusters that veto each other (one name, several ids),
   a record without strong identifiers joins the first of them in content
   order; the choice is arbitrary but reproducible, and the refused links are
   in the merge log.

Assumptions worth knowing: the public-suffix handling is a small built-in
table, not the full list; fuzzy matching is on names only and is single
linkage, so a chain of pairwise similar names (for example names that differ
only in a serial number) ends up in one entity; and blocking is a recall/speed
trade-off, so two similar names that share no blocking key (or that fall into
different pieces of a capped block) are not compared.  A merge that is wrong
biases every downstream estimate: over-merging shrinks the number of observed
entities and inflates overlap, under-merging does the opposite, which is why
:func:`threshold_sensitivity` exists.
"""

from __future__ import annotations

import math
import operator
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from missing_mass.core import Estimate, InsufficientDataError, MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.records import Record, Run

__all__ = [
    "DomainNormalizer",
    "IdNormalizer",
    "Merge",
    "NameLocationNormalizer",
    "NameNormalizer",
    "Normalizer",
    "Resolution",
    "ResolutionConfig",
    "ResolutionError",
    "ResolvedEntity",
    "SensitivityRow",
    "default_normalizers",
    "normalize_location",
    "normalize_name",
    "registered_domain",
    "resolve",
    "similarity",
    "threshold_sensitivity",
]


class ResolutionError(MissingMassError, ValueError):
    """The runs, records or configuration handed to the resolver are malformed."""


# --------------------------------------------------------------------- domains

#: Multi-label public suffixes recognised by :func:`registered_domain`.
MULTI_LABEL_SUFFIXES: frozenset[str] = frozenset(
    {
        "ac.jp", "ac.nz", "ac.uk", "ac.za", "co.id", "co.il", "co.in", "co.jp", "co.ke",
        "co.kr", "co.nz", "co.th", "co.uk", "co.za", "com.ar", "com.au", "com.br", "com.cn",
        "com.co", "com.eg", "com.hk", "com.mx", "com.my", "com.ng", "com.pe", "com.ph",
        "com.pk", "com.pl", "com.sa", "com.sg", "com.tr", "com.tw", "com.ua", "com.vn",
        "edu.au", "gov.au", "gov.uk", "ltd.uk", "me.uk", "ne.jp", "net.au", "net.br",
        "net.cn", "net.nz", "or.jp", "or.kr", "org.au", "org.br", "org.cn", "org.in",
        "org.nz", "org.uk", "org.za", "plc.uk",
    }
)  # fmt: skip

_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*://")
_MAX_HOST_LENGTH = 253
_MAX_LABEL_LENGTH = 63


def _valid_label(label: str) -> bool:
    if not label or len(label) > _MAX_LABEL_LENGTH:
        return False
    if label[0] == "-" or label[-1] == "-":
        return False
    return all(ch == "-" or ch.isalnum() for ch in label)


def registered_domain(url: str) -> str | None:
    """Registrable domain of a URL or bare host name.

    The host is extracted (scheme, user part, port, path, query and fragment
    are discarded), lower-cased and stripped of trailing dots.  The registrable
    domain is the public suffix plus one label, where the public suffix is the
    last label, or the last two labels when they appear in
    :data:`MULTI_LABEL_SUFFIXES`.  ``"https://www.shop.example.co.uk/x?y=1"``
    therefore gives ``"example.co.uk"`` and ``"WWW.Example.COM:8080"`` gives
    ``"example.com"``.

    This is an approximation of the public-suffix list: suffixes missing from
    the built-in table are treated as ordinary second-level domains.

    Returns
    -------
    str or None
        ``None`` for empty or syntactically invalid hosts, single-label hosts,
        bare public suffixes and IP addresses.
    """
    candidate: object = url
    if not isinstance(candidate, str):
        return None
    text = candidate.strip().lower()
    if not text or len(text) > 8192:
        return None
    match = _SCHEME.match(text)
    if match:
        text = text[match.end() :]
    elif text.startswith("//"):
        text = text[2:]
    for separator in ("/", "?", "#", "\\"):
        cut = text.find(separator)
        if cut >= 0:
            text = text[:cut]
    if "@" in text:
        text = text.rsplit("@", 1)[1]
    if text.startswith("mailto:"):
        text = text[7:]
    if "[" in text or "]" in text or text.count(":") > 1:
        return None  # IPv6 literal
    if ":" in text:
        text, port = text.split(":", 1)
        if port and not (port.isascii() and port.isdigit()):
            return None
    host = text.strip().rstrip(".")
    if not host or len(host) > _MAX_HOST_LENGTH:
        return None
    labels = host.split(".")
    if len(labels) < 2 or not all(_valid_label(label) for label in labels):
        return None
    if labels[-1].isdigit():
        return None  # IPv4 address (a top-level domain is never numeric)
    while len(labels) > 2 and labels[0] == "www":
        labels = labels[1:]
    if ".".join(labels[-2:]) in MULTI_LABEL_SUFFIXES:
        if len(labels) < 3:
            return None
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


# ----------------------------------------------------------------------- names

LEGAL_FORMS: frozenset[str] = frozenset(
    {
        "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co",
        "company", "gmbh", "ag", "sa", "sarl", "bv", "nv", "plc", "pty", "oy", "ab", "as",
        "srl", "spa", "kk", "llp", "lp",
    }
)  # fmt: skip

_DELETED = frozenset("'`.\u2019\u2018\u02bc")


def _fold(text: str) -> str:
    """Accent-free, case-folded text with punctuation removed and blanks collapsed."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    folded = unicodedata.normalize("NFKD", stripped.casefold()).replace("&", " and ")
    out: list[str] = []
    for ch in folded:
        if ch.isalnum():
            out.append(ch)
        elif ch in _DELETED or unicodedata.combining(ch):
            continue
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def normalize_name(name: str) -> str:
    """Canonical form of an entity name for comparison.

    Steps, in order: Unicode NFKD decomposition; removal of combining marks
    (accents); case folding; ``&`` becomes ``and``; apostrophes and full stops
    are deleted (``"Luigi's"`` -> ``"luigis"``, ``"S.A."`` -> ``"sa"``) and all
    other punctuation and symbols become a blank; runs of white space collapse
    to one blank; trailing legal-form tokens (:data:`LEGAL_FORMS`) are dropped
    repeatedly, but never so far that the name becomes empty.

    The function is idempotent.  A name with no letters or digits gives ``""``.
    """
    if not isinstance(name, str):
        raise ResolutionError(f"name must be a string, got {type(name).__name__}")
    tokens = _fold(name).split()
    while len(tokens) > 1 and tokens[-1] in LEGAL_FORMS:
        tokens.pop()
    return " ".join(tokens)


def normalize_location(location: str) -> str:
    """Canonical form of a location string (as :func:`normalize_name`, no legal forms)."""
    if not isinstance(location, str):
        raise ResolutionError(f"location must be a string, got {type(location).__name__}")
    return _fold(location)


# ------------------------------------------------------------------ similarity


def _common_affix_length(a: str, b: str, *, suffix: bool) -> int:
    """Length of the longest common prefix (or suffix) of ``a`` and ``b``.

    Found by bisection on slice comparisons, so two long names that differ only
    at one end cost ``O(n log n)`` character comparisons in compiled code rather
    than one interpreted step per shared character.
    """
    low, high = 0, min(len(a), len(b))
    while low < high:
        mid = (low + high + 1) // 2
        same = a[len(a) - mid :] == b[len(b) - mid :] if suffix else a[:mid] == b[:mid]
        if same:
            low = mid
        else:
            high = mid - 1
    return low


def _bounded_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance between ``a`` and ``b``, or ``limit + 1`` if it exceeds ``limit``.

    Only the diagonal band ``|i - j| <= limit`` of the dynamic-programming table
    is filled, and the computation stops as soon as a whole row exceeds the
    limit, so the cost is ``O(limit * min(len(a), len(b)))``.
    """
    if a == b:
        return 0
    over = limit + 1
    if abs(len(a) - len(b)) > limit:
        return over
    start = _common_affix_length(a, b, suffix=False)
    a, b = a[start:], b[start:]
    tail = _common_affix_length(a, b, suffix=True)
    if tail:
        a, b = a[:-tail], b[:-tail]
    if len(a) > len(b):
        a, b = b, a
    la, lb = len(a), len(b)
    if la == 0:
        return lb if lb <= limit else over
    prev = [j if j <= limit else over for j in range(lb + 1)]
    for i in range(1, la + 1):
        ca = a[i - 1]
        cur = [over] * (lb + 1)
        if i <= limit:
            cur[0] = i
        row_min = cur[0]
        for j in range(max(1, i - limit), min(lb, i + limit) + 1):
            cost = prev[j - 1] if ca == b[j - 1] else prev[j - 1] + 1
            other = prev[j] + 1
            if other < cost:
                cost = other
            other = cur[j - 1] + 1
            if other < cost:
                cost = other
            if cost > over:
                cost = over
            cur[j] = cost
            if cost < row_min:
                row_min = cost
        if row_min > limit:
            return over
        prev = cur
    return prev[lb] if prev[lb] <= limit else over


def _max_distance(length: int, threshold: float) -> int:
    """Largest distance ``d`` with ``1 - d / length >= threshold`` (tolerant of rounding)."""
    if threshold > 1.0:
        return -1
    return min(length, max(0, math.floor((1.0 - threshold) * length + 1e-9)))


def similarity(a: str, b: str) -> float:
    """Normalised Levenshtein similarity of two names, in ``[0, 1]``.

    Both names are passed through :func:`normalize_name`; the result is
    ``1 - d / max(len(a), len(b))`` where ``d`` is the Levenshtein (insert,
    delete, substitute) distance between the normalised names.  Two names that
    normalise to the same string, including two empty ones, have similarity 1.
    """
    left, right = normalize_name(a), normalize_name(b)
    longest = max(len(left), len(right))
    if longest == 0 or left == right:
        return 1.0
    return 1.0 - _bounded_distance(left, right, longest) / longest


# ----------------------------------------------------------------- normalisers


@runtime_checkable
class Normalizer(Protocol):
    """A rule that maps a record to a comparison key.

    Records with the same non-empty key of the same normaliser are linked.
    ``strong`` normalisers are applied before weak ones.  ``key`` returns
    ``None`` when the record lacks the information the rule needs.
    """

    @property
    def name(self) -> str:
        """Short label used in merge explanations."""
        ...

    @property
    def strong(self) -> bool:
        """Whether a shared key is strong evidence of identity."""
        ...

    def key(self, record: Record) -> str | None:
        """Comparison key of ``record``, or ``None``."""
        ...


def _text(value: object) -> str | None:
    """Stripped string form of a field; ``None`` for missing or blank values."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if not isinstance(value, (str, int, float)):
        raise ResolutionError(f"record fields must be strings, got {type(value).__name__}")
    text = str(value).strip()
    return text or None


def _name_key(record: Record) -> str | None:
    raw = _text(record.name)
    return (normalize_name(raw) or None) if raw is not None else None


def _location_key(record: Record) -> str | None:
    raw = _text(record.location)
    return (normalize_location(raw) or None) if raw is not None else None


class IdNormalizer:
    """Caller-supplied identifier, stripped of surrounding white space (strong)."""

    name: str = "id"
    strong: bool = True

    def key(self, record: Record) -> str | None:
        """The record's ``id`` or ``None``."""
        return _text(record.id)


class DomainNormalizer:
    """Registered domain of the record's URL (strong); see :func:`registered_domain`."""

    name: str = "domain"
    strong: bool = True

    def key(self, record: Record) -> str | None:
        """Registrable domain of ``record.url`` or ``None``."""
        raw = _text(record.url)
        return registered_domain(raw) if raw is not None else None


class NameLocationNormalizer:
    """Normalised name and normalised location together (weak).

    The key is ``"<name>|<location>"`` and exists only when both parts are
    non-empty.
    """

    name: str = "name+location"
    strong: bool = False

    def key(self, record: Record) -> str | None:
        """``"<name>|<location>"`` or ``None``."""
        name, location = _name_key(record), _location_key(record)
        if name is None or location is None:
            return None
        return f"{name}|{location}"


class NameNormalizer:
    """Normalised name alone (weak); see :func:`normalize_name`."""

    name: str = "name"
    strong: bool = False

    def key(self, record: Record) -> str | None:
        """Normalised ``record.name`` or ``None``."""
        return _name_key(record)


def default_normalizers() -> list[Normalizer]:
    """The built-in normalisers: id, domain, name + location, name."""
    return [IdNormalizer(), DomainNormalizer(), NameLocationNormalizer(), NameNormalizer()]


# --------------------------------------------------------------- result types


@dataclass(frozen=True)
class ResolutionConfig:
    """Settings of :func:`resolve`.

    Parameters
    ----------
    threshold:
        Minimum normalised Levenshtein similarity for a fuzzy link.  A value
        above 1 disables fuzzy merging.
    fuzzy:
        Whether to make fuzzy links at all.
    max_block_size:
        Largest number of distinct names compared exhaustively in one block;
        larger blocks are split by a longer prefix of the space-free name.
    """

    threshold: float = 0.90
    fuzzy: bool = True
    max_block_size: int = 400

    def __post_init__(self) -> None:
        threshold = self.threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ResolutionError("threshold must be a number")
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ResolutionError(f"threshold must be a finite positive number, got {threshold!r}")
        if isinstance(self.max_block_size, bool) or not isinstance(self.max_block_size, int):
            raise ResolutionError("max_block_size must be an integer")
        if self.max_block_size < 2:
            raise ResolutionError("max_block_size must be at least 2")


@dataclass(frozen=True)
class Merge:
    """One candidate link between two clusters and what became of it.

    Attributes
    ----------
    kind:
        ``"exact"`` (shared normaliser key) or ``"fuzzy"`` (similar names).
    normalizer, key:
        The normaliser and the shared key of an exact link; ``None`` for fuzzy.
    score:
        1.0 for exact links, the name similarity for fuzzy links.
    left, right:
        Descriptions of the two sides: record signatures for exact links, the
        two normalised names for fuzzy links.
    accepted:
        ``False`` when the link was vetoed.
    reason:
        Why the link was made or refused.
    """

    kind: Literal["exact", "fuzzy"]
    normalizer: str | None
    key: str | None
    score: float
    left: str
    right: str
    accepted: bool
    reason: str

    def describe(self) -> str:
        """One-line, human-readable account of the link."""
        verdict = "merged" if self.accepted else "kept apart"
        how = f"{self.normalizer}={self.key}" if self.kind == "exact" else f"score {self.score:.3f}"
        return f"{self.kind} [{how}] {verdict}: {self.left} <-> {self.right} ({self.reason})"


@dataclass(frozen=True)
class ResolvedEntity:
    """One resolved entity.

    Attributes
    ----------
    key:
        Canonical key: ``"id:<smallest id>"`` when any member has an id, else
        ``"domain:<smallest domain>"``, else ``"name:<name>|<location>"``.
    name:
        Most frequent raw name among the member records (ties: smallest).
    n_records:
        Number of member records.
    runs:
        Ids of the runs that returned the entity, in run order.
    aliases:
        The other distinct raw names, sorted.
    """

    key: str
    name: str
    n_records: int
    runs: tuple[str, ...]
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Resolution:
    """Outcome of :func:`resolve`.

    Attributes
    ----------
    entities:
        Resolved entities, in order of first appearance (run order, then
        position in the run); row ``i`` of ``history`` is ``entities[i]``.
    history:
        Entity-by-run count matrix; cell ``(i, t)`` is the sum of
        ``Record.count`` over the records of run ``t`` resolved to entity ``i``.
    merges:
        Every link that joined two clusters and every vetoed link, in the order
        they were processed.
    stats:
        Counters: ``n_runs``, ``n_records``, ``n_dropped`` (records without any
        key), ``n_within_run_duplicates``, ``n_signatures``, ``n_entities``,
        ``n_exact_merges``, ``n_fuzzy_merges``, ``n_vetoed``, ``n_names``,
        ``n_blocks``, ``n_capped_blocks``, ``n_comparisons``.
    config:
        The configuration that was used.
    """

    entities: tuple[ResolvedEntity, ...]
    history: CaptureHistory
    merges: tuple[Merge, ...]
    stats: dict[str, int]
    config: ResolutionConfig
    _merge_index: dict[str, tuple[int, ...]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def explain(self, key: str) -> list[str]:
        """Why the entity ``key`` looks the way it does.

        Returns one header line followed by one line per link that involved the
        entity, accepted or vetoed, in processing order.

        Raises
        ------
        KeyError
            If ``key`` is not the key of a resolved entity.
        """
        entity = next((e for e in self.entities if e.key == key), None)
        if entity is None:
            raise KeyError(f"unknown entity key: {key!r}")
        header = (
            f"{entity.key}: {entity.name!r}, {entity.n_records} record(s) "
            f"in run(s) {', '.join(entity.runs)}"
        )
        if entity.aliases:
            header += f"; also seen as {', '.join(repr(a) for a in entity.aliases)}"
        lines = [header]
        lines.extend(self.merges[i].describe() for i in self._merge_index.get(key, ()))
        if len(lines) == 1:
            lines.append("no links: every record of this entity has the same signature")
        return lines

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary of the configuration, counters, entities and merges."""
        return {
            "config": asdict(self.config),
            "stats": dict(self.stats),
            "entities": [
                {
                    "key": e.key,
                    "name": e.name,
                    "n_records": e.n_records,
                    "runs": list(e.runs),
                    "aliases": list(e.aliases),
                }
                for e in self.entities
            ],
            "merges": [asdict(m) for m in self.merges],
            "history": self.history.summary(),
        }


@dataclass(frozen=True)
class SensitivityRow:
    """Resolution and estimate at one fuzzy threshold.

    ``n_hat``, ``ci_low``, ``ci_high`` and ``recall`` are ``nan`` when the
    estimator raised :class:`~missing_mass.core.InsufficientDataError`.
    """

    threshold: float
    n_entities: int
    n_fuzzy_merges: int
    n_hat: float
    ci_low: float
    ci_high: float
    recall: float


# ------------------------------------------------------------------ union-find

#: A node is tried against at most this many incompatible clusters of a group.
_MAX_ANCHORS = 8
_ID, _DOMAIN, _NAME, _LOCATION, _KEYS = 0, 1, 2, 3, 4


class _Clusters:
    """Union-find over nodes carrying the caller id and domains of each cluster."""

    def __init__(self, signatures: Sequence[tuple[str, ...]]) -> None:
        n = len(signatures)
        self.parent = list(range(n))
        self.size = [1] * n
        self.ids = [sig[_ID] for sig in signatures]
        self.domains: list[frozenset[str]] = [
            frozenset((sig[_DOMAIN],)) if sig[_DOMAIN] else frozenset() for sig in signatures
        ]

    def find(self, node: int) -> int:
        parent = self.parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def conflict(self, a: int, b: int) -> str | None:
        """Reason why the clusters of ``a`` and ``b`` must stay apart, if any."""
        ra, rb = self.find(a), self.find(b)
        id_a, id_b = self.ids[ra], self.ids[rb]
        if id_a and id_b:
            if id_a != id_b:
                return f"vetoed: different ids ({min(id_a, id_b)} vs {max(id_a, id_b)})"
            return None
        dom_a, dom_b = self.domains[ra], self.domains[rb]
        if dom_a and dom_b and dom_a.isdisjoint(dom_b):
            first, second = sorted((", ".join(sorted(dom_a)), ", ".join(sorted(dom_b))))
            return f"vetoed: different domains ({first} vs {second})"
        return None

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if (self.size[ra], -ra) < (self.size[rb], -rb):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.ids[ra] = self.ids[ra] or self.ids[rb]
        self.domains[ra] = self.domains[ra] | self.domains[rb]


# -------------------------------------------------------------------- blocking

_MAX_SPLIT_DEPTH = 16


def _blocking_keys(name: str) -> set[str]:
    """Keys under which a normalised name is filed for fuzzy comparison.

    The first three and the last three characters of the space-free name and
    every token of four or more characters.  One edit can destroy at most the
    prefix key or the suffix key and one token key, so a single typo in a name
    of seven or more characters always leaves a key in common.
    """
    compact = name.replace(" ", "")
    keys = {"p:" + compact[:3], "s:" + compact[-3:]}
    keys.update("t:" + token for token in name.split() if len(token) >= 4)
    return keys


def _split_block(block: list[int], compact: Sequence[str], cap: int, depth: int) -> list[list[int]]:
    """Split an oversized block by ever longer prefixes of the space-free name."""
    done: list[list[int]] = []
    pending = [(block, depth)]
    while pending:
        members, level = pending.pop()
        if len(members) <= cap:
            if len(members) > 1:
                done.append(members)
            continue
        if level > _MAX_SPLIT_DEPTH:
            done.extend(members[i : i + cap] for i in range(0, len(members), cap))
            continue
        parts: dict[str, list[int]] = {}
        for index in members:
            parts.setdefault(compact[index][:level], []).append(index)
        pending.extend((part, level + 1) for part in parts.values())
    return done


def _build_blocks(names: Sequence[str], cap: int) -> tuple[list[list[int]], int]:
    """Blocks of name indices to compare exhaustively, and how many were capped."""
    compact = [name.replace(" ", "") for name in names]
    raw: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        for key in _blocking_keys(name):
            raw.setdefault(key, []).append(index)
    blocks: list[list[int]] = []
    capped = 0
    for key in sorted(raw):
        members = raw[key]
        if len(members) < 2:
            continue
        if len(members) <= cap:
            blocks.append(members)
            continue
        capped += 1
        blocks.extend(_split_block(members, compact, cap, 4 if key.startswith("p:") else 1))
    return blocks, capped


def _fuzzy_candidates(
    names: Sequence[str], threshold: float, cap: int
) -> tuple[list[tuple[float, str, str]], dict[str, int]]:
    """All compared name pairs that reach ``threshold``, in processing order."""
    blocks, capped = _build_blocks(names, cap)
    lengths = [len(name) for name in names]
    masks = [0] * len(names)
    for index, name in enumerate(names):
        mask = 0
        for ch in set(name):
            mask |= 1 << (ord(ch) & 63)
        masks[index] = mask
    limit_by_length = [_max_distance(n, threshold) for n in range(max(lengths, default=0) + 1)]
    n = len(names)
    seen: set[int] = set()
    found: list[tuple[float, str, str]] = []
    comparisons = 0
    for block in blocks:
        order = sorted(block, key=lambda i: (lengths[i], i))
        size = len(order)
        for x in range(size - 1):
            i = order[x]
            len_i, mask_i = lengths[i], masks[i]
            for y in range(x + 1, size):
                j = order[y]
                len_j = lengths[j]
                limit = limit_by_length[len_j]
                if len_j - len_i > limit:
                    break
                # Each edit changes the set of characters by at most two members.
                if limit == 0 or (mask_i ^ masks[j]).bit_count() > 2 * limit:
                    continue
                pair = i * n + j if i < j else j * n + i
                if pair in seen:
                    continue
                seen.add(pair)
                comparisons += 1
                distance = _bounded_distance(names[i], names[j], limit)
                if distance <= limit:
                    low, high = (names[i], names[j]) if i < j else (names[j], names[i])
                    found.append((1.0 - distance / len_j, low, high))
    found.sort(key=lambda item: (-item[0], item[1], item[2]))
    stats = {"n_blocks": len(blocks), "n_capped_blocks": capped, "n_comparisons": comparisons}
    return found, stats


# -------------------------------------------------------------------- resolve


def _label(signature: tuple[str, ...], normalizers: Sequence[Normalizer]) -> str:
    """Readable description of a node."""
    parts = [
        f"{title}={signature[slot]}"
        for title, slot in (("name", _NAME), ("location", _LOCATION), ("id", _ID))
        if signature[slot]
    ]
    if signature[_DOMAIN]:
        parts.append(f"domain={signature[_DOMAIN]}")
    if not parts:
        parts = [
            f"{norm.name}={signature[_KEYS + pos]}"
            for pos, norm in enumerate(normalizers)
            if signature[_KEYS + pos]
        ]
    return ", ".join(parts)


def _check_runs(runs: Sequence[Run]) -> tuple[tuple[str, ...], tuple[float, ...] | None]:
    given: object = runs
    if isinstance(given, (str, bytes)) or not isinstance(given, Sequence):
        raise ResolutionError("runs must be a sequence of Run objects")
    run_ids: list[str] = []
    costs: list[float] = []
    for run in runs:
        if not isinstance(run, Run):
            raise ResolutionError(f"runs must contain Run objects, got {type(run).__name__}")
        if not isinstance(run.run_id, str) or not run.run_id:
            raise ResolutionError("every run needs a non-empty string run_id")
        run_ids.append(run.run_id)
        if run.cost is not None:
            try:
                cost = float(run.cost)
            except (TypeError, ValueError) as exc:
                raise ResolutionError(f"run {run.run_id!r}: cost must be a number") from exc
            if not math.isfinite(cost) or cost < 0.0:
                raise ResolutionError(f"run {run.run_id!r}: cost must be finite and non-negative")
            costs.append(cost)
    if len(set(run_ids)) != len(run_ids):
        duplicated = sorted(k for k, v in Counter(run_ids).items() if v > 1)
        raise ResolutionError(f"run ids must be unique; repeated: {duplicated}")
    all_costed = bool(run_ids) and len(costs) == len(run_ids)
    return tuple(run_ids), (tuple(costs) if all_costed else None)


def _record_count(record: Record, run_id: str) -> int:
    if isinstance(record.count, bool):
        raise ResolutionError(f"run {run_id!r}: record count must be a positive integer")
    try:
        count = operator.index(record.count)
    except TypeError as exc:
        raise ResolutionError(f"run {run_id!r}: record count must be a positive integer") from exc
    if count < 1:
        raise ResolutionError(f"run {run_id!r}: record count must be at least 1, got {count}")
    return count


def _signature(record: Record, normalizers: Sequence[Normalizer]) -> tuple[str, ...] | None:
    """Signature of a record, or ``None`` when no normaliser gives it a key."""
    keys: list[str] = []
    for norm in normalizers:
        key = norm.key(record)
        if key is not None and not isinstance(key, str):
            raise ResolutionError(f"normaliser {norm.name!r} returned a non-string key")
        keys.append(key or "")
    if not any(keys):
        return None
    raw_url = _text(record.url)
    return (
        _text(record.id) or "",
        (registered_domain(raw_url) or "") if raw_url is not None else "",
        _name_key(record) or "",
        _location_key(record) or "",
        *keys,
    )


def resolve(
    runs: Sequence[Run],
    config: ResolutionConfig | None = None,
    normalizers: Sequence[Normalizer] | None = None,
) -> Resolution:
    """Resolve the records of several runs into entities and a capture history.

    Parameters
    ----------
    runs:
        The runs, in execution order.  Run ids must be unique.
    config:
        Thresholds and limits; defaults to ``ResolutionConfig()``.
    normalizers:
        Linking rules; defaults to :func:`default_normalizers`.  Strong rules
        are applied first, otherwise the given order is kept.

    Returns
    -------
    Resolution
        Entities, the capture history, the merge log and counters.  The
        partition of records into entities depends only on the multiset of
        records, not on their order or on the order of the runs; the *row
        order* of the history follows first appearance, as in
        :meth:`CaptureHistory.from_runs`.  Costs are carried over when every
        run has one.

    Raises
    ------
    ResolutionError
        For malformed runs, records (non-positive counts, non-text fields),
        normalisers or configuration.

    Notes
    -----
    Records for which no normaliser yields a key are dropped and counted in
    ``stats["n_dropped"]``.  A run that returns the same entity several times
    contributes one incidence and the sum of the record counts; the surplus
    records are counted in ``stats["n_within_run_duplicates"]``.
    """
    cfg = config if config is not None else ResolutionConfig()
    if not isinstance(cfg, ResolutionConfig):
        raise ResolutionError("config must be a ResolutionConfig")
    rules: list[Normalizer] = (
        list(normalizers) if normalizers is not None else default_normalizers()
    )
    for rule in rules:
        if not isinstance(rule, Normalizer):
            raise ResolutionError("normalizers must provide name, strong and key(record)")
    run_ids, costs = _check_runs(runs)

    # ---- records -> signatures (nodes)
    # Records repeat across runs; the field types are part of the cache key because
    # ``Record(id=1) == Record(id=True)`` although the two resolve differently.
    cache: dict[tuple[object, ...], tuple[str, ...] | None] = {}
    rows: list[tuple[int, tuple[str, ...], str, int]] = []
    n_records = n_dropped = 0
    for t, run in enumerate(runs):
        try:
            records = tuple(run.records)
        except TypeError as exc:
            raise ResolutionError(f"run {run.run_id!r}: records must be iterable") from exc
        for record in records:
            if not isinstance(record, Record):
                raise ResolutionError(
                    f"run {run.run_id!r}: expected Record, got {type(record).__name__}"
                )
            n_records += 1
            count = _record_count(record, run.run_id)
            fields = (record.id, record.name, record.url, record.location)
            cache_key = (record, *(type(value) for value in fields))
            try:
                known = cache_key in cache
            except TypeError as exc:
                raise ResolutionError(f"run {run.run_id!r}: record fields must be text") from exc
            if not known:
                cache[cache_key] = _signature(record, rules)
            signature = cache[cache_key]
            if signature is None:
                n_dropped += 1
                continue
            raw_name = " ".join((_text(record.name) or "").split())
            rows.append((t, signature, raw_name, count))

    signatures = sorted({row[1] for row in rows})
    node_of = {sig: node for node, sig in enumerate(signatures)}
    labels = [_label(sig, rules) for sig in signatures]
    clusters = _Clusters(signatures)
    merges: list[Merge] = []
    merge_nodes: list[tuple[int, int]] = []

    def log_link(
        kind: Literal["exact", "fuzzy"],
        pair: tuple[int, int],
        normalizer: str | None,
        key: str | None,
        score: float,
        sides: tuple[str, str],
        accepted: bool,
        reason: str,
    ) -> None:
        merges.append(Merge(kind, normalizer, key, score, sides[0], sides[1], accepted, reason))
        merge_nodes.append(pair)

    # ---- stage 1: exact links, strong normalisers first
    ordered = sorted(enumerate(rules), key=lambda item: (not item[1].strong, item[0]))
    for pos, rule in ordered:
        groups: dict[str, list[int]] = {}
        for node, sig in enumerate(signatures):
            if sig[_KEYS + pos]:
                groups.setdefault(sig[_KEYS + pos], []).append(node)
        for key in sorted(groups):
            members = groups[key]
            # Anchors are the mutually incompatible clusters met so far in this group; a
            # node joins the first anchor that does not veto it, else becomes an anchor.
            anchors = [members[0]]
            for node in members[1:]:
                refused: tuple[int, str] | None = None
                for anchor in anchors[:_MAX_ANCHORS]:
                    if clusters.find(anchor) == clusters.find(node):
                        break
                    sides = (labels[anchor], labels[node])
                    refusal = clusters.conflict(anchor, node)
                    if refusal is None:
                        clusters.union(anchor, node)
                        accepted = f"same {rule.name} key"
                        log_link(
                            "exact", (anchor, node), rule.name, key, 1.0, sides, True, accepted
                        )
                        break
                    if refused is None:
                        refused = (anchor, refusal)
                else:
                    anchors.append(node)
                    if refused is not None:
                        sides = (labels[refused[0]], labels[node])
                        log_link(
                            "exact",
                            (refused[0], node),
                            rule.name,
                            key,
                            1.0,
                            sides,
                            False,
                            refused[1],
                        )

    # ---- stage 2: fuzzy links between distinct normalised names
    nodes_by_name: dict[str, list[int]] = {}
    for node, sig in enumerate(signatures):
        if sig[_NAME]:
            nodes_by_name.setdefault(sig[_NAME], []).append(node)
    names = sorted(nodes_by_name)
    block_stats = {"n_blocks": 0, "n_capped_blocks": 0, "n_comparisons": 0}
    if cfg.fuzzy and cfg.threshold <= 1.0 and len(names) > 1:
        candidates, block_stats = _fuzzy_candidates(names, cfg.threshold, cfg.max_block_size)
        for score, left, right in candidates:
            similar = f"name similarity {score:.3f} >= threshold {cfg.threshold:g}"
            for a in _representatives(clusters, nodes_by_name[left]):
                for b in _representatives(clusters, nodes_by_name[right]):
                    if clusters.find(a) == clusters.find(b):
                        continue
                    refusal = clusters.conflict(a, b)
                    if refusal is None:
                        clusters.union(a, b)
                    log_link(
                        "fuzzy", (a, b), None, None, score, (left, right),
                        refusal is None, refusal or similar,
                    )  # fmt: skip

    # ---- entities
    members_of: dict[int, list[int]] = {}
    for node in range(len(signatures)):
        members_of.setdefault(clusters.find(node), []).append(node)
    key_of_root: dict[int, str] = {}
    fallback_name: dict[int, str] = {}
    taken: Counter[str] = Counter()
    for root in sorted(members_of, key=lambda r: members_of[r][0]):
        base = _entity_key([signatures[node] for node in members_of[root]], rules)
        taken[base] += 1
        fallback_name[root] = base.split(":", 1)[1]
        key_of_root[root] = base if taken[base] == 1 else f"{base}#{taken[base]}"

    row_of: dict[int, int] = {}
    cells: dict[tuple[int, int], int] = {}
    raw_names: list[Counter[str]] = []
    record_counts: list[int] = []
    roots: list[int] = []
    duplicates = 0
    for t, signature, raw_name, count in rows:
        root = clusters.find(node_of[signature])
        row = row_of.setdefault(root, len(row_of))
        if row == len(roots):
            roots.append(root)
            raw_names.append(Counter())
            record_counts.append(0)
        record_counts[row] += 1
        if raw_name:
            raw_names[row][raw_name] += 1
        if (row, t) in cells:
            duplicates += 1
        cells[(row, t)] = cells.get((row, t), 0) + count

    limit = int(np.iinfo(np.int64).max)
    counts = np.zeros((len(roots), len(run_ids)), dtype=np.int64)
    runs_of: list[list[str]] = [[] for _ in roots]
    for (row, t), total in sorted(cells.items()):
        if total > limit:
            raise ResolutionError("record counts are too large for 64-bit integer arithmetic")
        counts[row, t] = total
        runs_of[row].append(run_ids[t])
    if counts.size and float(counts.sum(dtype=np.float64)) > float(limit):
        raise ResolutionError("record counts are too large for 64-bit integer arithmetic")

    entities: list[ResolvedEntity] = []
    for row, root in enumerate(roots):
        key = key_of_root[root]
        tally = raw_names[row]
        ranked = sorted(tally, key=lambda raw: (-tally[raw], raw))
        display = ranked[0] if ranked else fallback_name[root]
        entities.append(
            ResolvedEntity(
                key, display, record_counts[row], tuple(runs_of[row]), tuple(sorted(ranked[1:]))
            )
        )

    index: dict[str, list[int]] = {}
    for position, (a, b) in enumerate(merge_nodes):
        for touched in dict.fromkeys(
            (key_of_root[clusters.find(a)], key_of_root[clusters.find(b)])
        ):
            index.setdefault(touched, []).append(position)

    history = CaptureHistory(counts, tuple(e.key for e in entities), run_ids, costs)
    stats = {
        "n_runs": len(run_ids),
        "n_records": n_records,
        "n_dropped": n_dropped,
        "n_within_run_duplicates": duplicates,
        "n_signatures": len(signatures),
        "n_entities": len(entities),
        "n_exact_merges": sum(1 for m in merges if m.accepted and m.kind == "exact"),
        "n_fuzzy_merges": sum(1 for m in merges if m.accepted and m.kind == "fuzzy"),
        "n_vetoed": sum(1 for m in merges if not m.accepted),
        "n_names": len(names),
        **block_stats,
    }
    return Resolution(
        entities=tuple(entities),
        history=history,
        merges=tuple(merges),
        stats=stats,
        config=cfg,
        _merge_index={key: tuple(positions) for key, positions in index.items()},
    )


def _representatives(clusters: _Clusters, nodes: Sequence[int]) -> list[int]:
    """One node per distinct cluster among ``nodes`` (at most ``_MAX_ANCHORS``)."""
    seen: dict[int, int] = {}
    for node in nodes:
        seen.setdefault(clusters.find(node), node)
        if len(seen) >= _MAX_ANCHORS:
            break
    return list(seen.values())


def _entity_key(members: Sequence[tuple[str, ...]], normalizers: Sequence[Normalizer]) -> str:
    """Canonical key of a cluster from the signatures of its members."""
    ids = [sig[_ID] for sig in members if sig[_ID]]
    if ids:
        return f"id:{min(ids)}"
    domains = [sig[_DOMAIN] for sig in members if sig[_DOMAIN]]
    if domains:
        return f"domain:{min(domains)}"
    named = [(sig[_NAME], sig[_LOCATION]) for sig in members if sig[_NAME]]
    if named:
        name, location = min(named)
        return f"name:{name}|{location}"
    for pos, norm in enumerate(normalizers):
        keys = [sig[_KEYS + pos] for sig in members if sig[_KEYS + pos]]
        if keys:
            return f"{norm.name}:{min(keys)}"
    raise ResolutionError("a cluster without any key cannot exist")  # pragma: no cover


# ----------------------------------------------------------------- sensitivity


def threshold_sensitivity(
    runs: Sequence[Run],
    thresholds: Sequence[float],
    estimator: Callable[[CaptureHistory], Estimate],
    config: ResolutionConfig | None = None,
    normalizers: Sequence[Normalizer] | None = None,
) -> list[SensitivityRow]:
    """How the estimate moves with the fuzzy-matching threshold.

    The runs are resolved once per threshold (other settings come from
    ``config``) and ``estimator`` is applied to each capture history.  A
    threshold above 1 means "no fuzzy merging".  Because fuzzy links are made
    in decreasing similarity, the partition at a lower threshold is a
    coarsening of the partition at a higher one, so ``n_entities`` never
    increases as the threshold decreases.

    Returns
    -------
    list of SensitivityRow
        One row per threshold, in the order given.  When the estimator raises
        :class:`~missing_mass.core.InsufficientDataError` the row holds ``nan``
        for ``n_hat``, ``ci_low``, ``ci_high`` and ``recall``.
    """
    base = config if config is not None else ResolutionConfig()
    if not isinstance(base, ResolutionConfig):
        raise ResolutionError("config must be a ResolutionConfig")
    if isinstance(thresholds, (str, bytes)) or not isinstance(thresholds, Sequence):
        raise ResolutionError("thresholds must be a sequence of numbers")
    out: list[SensitivityRow] = []
    for threshold in thresholds:
        resolution = resolve(runs, replace(base, threshold=threshold), normalizers)
        n_hat = ci_low = ci_high = recall = math.nan
        try:
            estimate = estimator(resolution.history)
        except InsufficientDataError:
            pass
        else:
            n_hat, ci_low, ci_high = estimate.n_hat, estimate.ci_low, estimate.ci_high
            recall = estimate.recall
        out.append(
            SensitivityRow(
                threshold=float(threshold),
                n_entities=resolution.stats["n_entities"],
                n_fuzzy_merges=resolution.stats["n_fuzzy_merges"],
                n_hat=float(n_hat),
                ci_low=float(ci_low),
                ci_high=float(ci_high),
                recall=float(recall),
            )
        )
    return out
