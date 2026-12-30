"""A deterministic, fully offline replay corpus with enumerable ground truth.

The corpus is a synthetic directory of fictional companies.  Every company
(an *entity*) has a handful of structured attributes and between one and four
short text documents that describe it in varying vocabulary.  An *information
need* is a conjunction of conditions on the attributes, so its ground truth
(the set of entities that satisfy it) can be enumerated exactly.  Each need
comes with a pool of query formulations; running one formulation through BM25
and keeping the retrieved documents whose entity satisfies the need is one
*pass*.  Several passes over the same need give the repeated, overlapping,
incomplete samples that capture-recapture estimators are designed for, with
the true population size known.

Why this is a useful test bed
-----------------------------
* Capture probabilities are heterogeneous: popular entities have more and
  longer documents and are retrieved by more formulations.
* Passes are dependent: formulations share words, so they tend to reach the
  same documents.
* Part of the truth is unreachable at a fixed cut-off, as in real retrieval.
* Surface names differ between documents of one entity, so entity resolution
  has real work to do before the capture histories can be built.

Everything is generated from ``random.Random(seed)``; no network access, no
clock and no process-dependent iteration order is involved, hence the same
seed always gives byte-identical output.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from missing_mass.bm25 import BM25Index, tokenize
from missing_mass.core import MissingMassError
from missing_mass.records import Record, Run

__all__ = [
    "CompanyEntity",
    "Condition",
    "Corpus",
    "Document",
    "InformationNeed",
    "PassResult",
    "UnknownNeedError",
    "build_corpus",
    "run_pass",
    "write_corpus",
]

DEFAULT_SEED = 20260101
FIRST_YEAR = 1950
LAST_YEAR = 2025
MIN_DOCUMENT_TOKENS = 15
MAX_DOCUMENT_TOKENS = 80
N_FORMULATIONS = 16

DOCUMENT_TYPES: tuple[str, ...] = ("profile", "directory", "news", "review")
# Document types that show the entity's web address.
_URL_TYPES = frozenset({"profile", "directory"})

SIZES: tuple[tuple[str, float], ...] = (("small", 0.55), ("medium", 0.30), ("large", 0.15))
OWNERSHIPS: tuple[tuple[str, float], ...] = (
    ("family-owned", 0.35),
    ("cooperative", 0.15),
    ("listed", 0.15),
    ("venture-backed", 0.35),
)

# industry -> (synonymous phrasings, words used at the end of company names)
INDUSTRIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "robotics": (
        (
            "robotics",
            "robot automation",
            "autonomous machines",
            "industrial robots",
            "robotic systems",
        ),
        ("Robotics", "Automation", "Machines"),
    ),
    "logistics software": (
        (
            "logistics software",
            "freight management software",
            "supply chain software",
            "shipping platform",
            "delivery routing software",
        ),
        ("Logistics", "Freight", "Routing"),
    ),
    "specialty coffee roasting": (
        (
            "specialty coffee roasting",
            "coffee roaster",
            "small batch coffee",
            "artisan coffee roastery",
            "single origin coffee roasters",
        ),
        ("Coffee", "Roasters", "Roastery"),
    ),
    "board game publishing": (
        (
            "board game publishing",
            "tabletop games publisher",
            "card and board games",
            "board game studio",
            "strategy game maker",
        ),
        ("Games", "Tabletop", "Play"),
    ),
    "bicycle manufacturing": (
        (
            "bicycle manufacturing",
            "bike maker",
            "cycle works",
            "handmade bicycles",
            "bicycle frame builder",
        ),
        ("Cycles", "Bicycles", "Bikes"),
    ),
    "weather analytics": (
        (
            "weather analytics",
            "forecast data services",
            "climate data analysis",
            "meteorological analytics",
            "weather forecasting software",
        ),
        ("Weather", "Forecast", "Skies"),
    ),
    "bookbinding": (
        (
            "bookbinding",
            "book binder",
            "hand bound books",
            "bindery",
            "book repair and binding",
        ),
        ("Bindery", "Bookbinders", "Press"),
    ),
    "urban farming equipment": (
        (
            "urban farming equipment",
            "vertical farm systems",
            "rooftop garden equipment",
            "indoor growing systems",
            "city greenhouse equipment",
        ),
        ("Farms", "Growers", "Greenhouse"),
    ),
    "map making": (
        (
            "map making",
            "cartography",
            "custom maps",
            "mapping studio",
            "atlas publisher",
        ),
        ("Maps", "Cartography", "Atlas"),
    ),
    "furniture restoration": (
        (
            "furniture restoration",
            "antique furniture repair",
            "furniture refinishing",
            "chair and table restoration",
            "upholstery and woodwork repair",
        ),
        ("Restoration", "Furniture", "Workshop"),
    ),
    "musical instrument making": (
        (
            "musical instrument making",
            "guitar maker",
            "instrument workshop",
            "violin and guitar builders",
            "handcrafted instruments",
        ),
        ("Instruments", "Guitars", "Strings"),
    ),
    "craft bakery": (
        (
            "craft bakery",
            "artisan bread bakery",
            "sourdough bakery",
            "bread and pastry shop",
            "neighbourhood bakery",
        ),
        ("Bakery", "Bread", "Ovens"),
    ),
    "ceramics studio": (
        (
            "ceramics studio",
            "pottery workshop",
            "handmade tableware",
            "stoneware pottery",
            "ceramic tableware maker",
        ),
        ("Ceramics", "Pottery", "Clay"),
    ),
    "independent bookshop": (
        (
            "independent bookshop",
            "bookstore",
            "book seller",
            "secondhand books shop",
            "local bookshop",
        ),
        ("Bookshop", "Booksellers", "Pages"),
    ),
    "translation services": (
        (
            "translation services",
            "language translation agency",
            "document translation",
            "localisation services",
            "translators and interpreters",
        ),
        ("Translations", "Languages", "Lingua"),
    ),
    "solar installation": (
        (
            "solar installation",
            "rooftop solar panels",
            "solar energy installer",
            "photovoltaic systems",
            "home solar contractor",
        ),
        ("Solar", "Sun", "Energy"),
    ),
}

# country -> (sampling weight, cities, legal suffix used in that country)
COUNTRIES: dict[str, tuple[float, tuple[str, ...], str]] = {
    "Germany": (0.20, ("Berlin", "Munich", "Hamburg", "Leipzig"), "GmbH"),
    "United States": (
        0.18,
        ("Portland", "Austin", "Denver", "Pittsburgh", "Minneapolis"),
        "Inc.",
    ),
    "Canada": (0.10, ("Toronto", "Vancouver", "Montreal", "Halifax"), "Ltd."),
    "United Kingdom": (0.10, ("Manchester", "Bristol", "Edinburgh", "Leeds"), "Limited"),
    "France": (0.07, ("Lyon", "Nantes", "Toulouse"), "SARL"),
    "Japan": (0.07, ("Osaka", "Kyoto", "Sapporo"), "K.K."),
    "Brazil": (0.06, ("Curitiba", "Recife", "Porto Alegre"), "Ltda"),
    "Netherlands": (0.05, ("Utrecht", "Rotterdam", "Eindhoven"), "B.V."),
    "Italy": (0.05, ("Turin", "Bologna", "Verona"), "S.r.l."),
    "Australia": (0.05, ("Melbourne", "Brisbane", "Adelaide"), "Pty Ltd"),
    "Sweden": (0.04, ("Gothenburg", "Uppsala", "Malmo"), "AB"),
    "Mexico": (0.03, ("Guadalajara", "Monterrey", "Puebla"), "S.A."),
}

_NAME_HEADS = [
    "Hal",
    "Bren",
    "Kor",
    "Mar",
    "Tal",
    "Ven",
    "Lun",
    "Ost",
    "Fen",
    "Gar",
    "Hel",
    "Iver",
    "Jor",
    "Kel",
    "Lor",
    "Mon",
    "Nor",
    "Pel",
    "Quin",
    "Ros",
    "Sel",
    "Tor",
    "Ul",
    "Vas",
    "Wil",
    "Yar",
    "Zan",
    "Ard",
    "Bel",
    "Cas",
    "Dor",
    "El",
]
_NAME_MIDDLES = ("vor", "da", "li", "ne", "ra", "to", "mi", "ka", "be", "lo", "", "")
_NAME_ENDS = [
    "sen",
    "berg",
    "wick",
    "ford",
    "mont",
    "dale",
    "field",
    "holm",
    "stad",
    "ley",
    "ton",
    "ville",
    "gate",
    "mere",
    "worth",
    "ham",
]
_NAME_QUALIFIERS = (
    "Field",
    "North",
    "Harbor",
    "Bridge",
    "Union",
    "Valley",
    "Summit",
    "River",
    "Meadow",
    "Lake",
)
_GENERIC_TAILS = (
    "Works",
    "Group",
    "Collective",
    "Partners",
    "Studio",
    "Company",
    "Brothers",
    "Trading",
    "International",
    "Manufacturing",
)
_TAIL_ABBREVIATIONS = {
    "Manufacturing": "Mfg",
    "Company": "Co",
    "Brothers": "Bros",
    "International": "Intl",
    "Partners": "Ptnrs",
    "Group": "Grp",
}

_NOUNS = ("company", "business", "firm", "outfit")
_COUNTRIES_WITH_ARTICLE = frozenset({"United States", "United Kingdom", "Netherlands"})

_OWNERSHIP_SENTENCES: dict[str, tuple[str, ...]] = {
    "family-owned": (
        "It is family-owned.",
        "A family business run by the founding family.",
        "Family run across generations.",
    ),
    "cooperative": (
        "It is organised as a cooperative.",
        "A worker-owned co-op.",
        "Member-owned and run as a cooperative.",
    ),
    "listed": (
        "It is a listed company.",
        "Publicly traded on the stock exchange.",
        "A public company with listed shares.",
    ),
    "venture-backed": (
        "It is venture-backed.",
        "An investor-backed startup.",
        "Funded by venture capital.",
    ),
}
_SIZE_SENTENCES: dict[str, tuple[str, ...]] = {
    "small": (
        "A small team.",
        "Fewer than 50 employees.",
        "A small independent business.",
    ),
    "medium": (
        "A mid-sized employer.",
        "Around 200 employees.",
        "A medium sized business.",
    ),
    "large": (
        "A large employer.",
        "More than 500 employees.",
        "A major company with a large workforce.",
    ),
}
_YOUNG_SENTENCES = ("A young company.", "Recently founded.", "Still a startup at heart.")
_OLD_SENTENCES = (
    "Long established.",
    "Decades of tradition.",
    "A heritage name in the trade.",
)
_NEWS_EVENTS = (
    "has opened a second workshop",
    "announced a new product line this week",
    "is hiring for the coming season",
    "marked its anniversary with an open day",
    "signed a supply agreement with a regional partner",
    "moved to larger premises near the station",
)
_FILLERS: dict[str, tuple[str, ...]] = {
    "profile": (
        "The team works with customers across the region and takes orders by mail.",
        "Visitors are welcome on weekdays and tours can be booked in advance.",
        "Its catalogue is updated every season and old editions stay available.",
        "The workshop keeps a waiting list during the busiest months of the year.",
        "Staff give talks at local schools and host an open day each spring.",
        "Orders are packed by hand and shipped within a few working days.",
        "The founders still answer most customer letters themselves.",
        "A newsletter goes out to subscribers at the start of every month.",
    ),
    "directory": (
        "Listing verified this year.",
        "Opening hours on request.",
        "Contact by phone or mail.",
        "Parking available nearby.",
        "Member of the local chamber of commerce.",
        "Accepts orders from trade and private customers.",
        "Languages spoken at the counter include English.",
        "Entry updated by the directory editors after a site visit.",
    ),
    "news": (
        "A spokesperson said demand had grown steadily over the past two years.",
        "Local officials welcomed the news and praised the jobs it brings.",
        "Customers queued outside on the first morning despite the rain.",
        "The plans were first presented at a trade fair earlier this year.",
        "Further details are expected at a public meeting next month.",
        "Neighbouring businesses said the change would bring more visitors to the street.",
        "The announcement follows a year of steady orders from regional customers.",
        "Residents can read the full statement at the town library.",
    ),
    "review": (
        "Delivery was quick and the parcel arrived carefully packed.",
        "Prices are fair for the quality and the staff answer questions patiently.",
        "We will order again before the end of the year.",
        "A friend recommended them and we were not disappointed.",
        "The only drawback was a short wait at the counter on Saturday.",
        "Everything was explained clearly and nothing felt rushed.",
        "Four stars from us, five if the opening hours were longer.",
        "Our second visit was just as good as the first.",
    ),
}

_QUERY_TEMPLATES = (
    "{x}",
    "{x} companies",
    "list of {x} companies",
    "directory of {x} businesses",
    "which companies are {x}",
    "find {x} firms",
    "{x} company profile",
    "top {x} businesses",
)
_SIZE_QUERY_PHRASES: dict[str, tuple[str, ...]] = {
    "small": ("small", "small team", "fewer than 50 employees", "small independent"),
    "medium": ("medium sized", "mid-sized", "around 200 employees", "medium sized employer"),
    "large": ("large", "large employer", "more than 500 employees", "major large workforce"),
}
_OWNERSHIP_QUERY_PHRASES: dict[str, tuple[str, ...]] = {
    "family-owned": (
        "family-owned",
        "family business",
        "family run",
        "owned by the founding family",
    ),
    "cooperative": ("cooperative", "co-op", "worker-owned", "member-owned cooperative"),
    "listed": ("listed", "publicly traded", "public company", "stock exchange listed"),
    "venture-backed": (
        "venture-backed",
        "investor-backed startup",
        "venture capital funded",
        "backed by venture capital",
    ),
}

_ATTRIBUTES = frozenset({"industry", "country", "city", "size", "ownership", "founded"})
_OPERATORS = frozenset({"eq", "ge", "le"})


class UnknownNeedError(MissingMassError, KeyError):
    """The requested information need does not exist in the corpus."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


@dataclass(frozen=True)
class CompanyEntity:
    """A fictional company with the attributes the information needs refer to.

    Attributes
    ----------
    entity_id:
        Stable identifier, ``"E000001"`` onwards in generation order.
    name:
        Canonical name, unique within a corpus (two or three words).
    domain:
        ``"<slug>.example"``; the slug is the hyphenated lower-case name.
    industry, city, country, size, ownership:
        Categorical attributes; ``size`` is one of ``small``, ``medium``,
        ``large`` and ``ownership`` one of ``family-owned``, ``cooperative``,
        ``listed``, ``venture-backed``.
    founded:
        Founding year, 1950 to 2025.
    popularity:
        Positive score drawn from a standard lognormal distribution
        (``exp(Z)`` with ``Z ~ N(0, 1)``).  It drives the number, length and
        attribute richness of the entity's documents and is therefore the
        source of unequal capture probabilities.
    """

    entity_id: str
    name: str
    domain: str
    industry: str
    city: str
    country: str
    founded: int
    size: str
    ownership: str
    popularity: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary of all attributes."""
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "domain": self.domain,
            "industry": self.industry,
            "city": self.city,
            "country": self.country,
            "founded": self.founded,
            "size": self.size,
            "ownership": self.ownership,
            "popularity": self.popularity,
        }


@dataclass(frozen=True)
class Document:
    """One short text about exactly one entity.

    Attributes
    ----------
    doc_id:
        Stable identifier, ``"D0000001"`` onwards; documents are stored in
        this order, so the position in :attr:`Corpus.documents` is the BM25
        document index.
    entity_id:
        The entity the document is about.
    doc_type:
        ``profile``, ``directory``, ``news`` or ``review``.
    surface_name:
        The name as written in this document.  It can differ from the
        canonical name: a legal suffix may be added, the name may be in upper
        case or abbreviated.
    url:
        ``"https://<domain>"`` for profile pages and directory listings,
        ``None`` for news items and reviews.
    text:
        The document text, 15 to 80 tokens.
    """

    doc_id: str
    entity_id: str
    doc_type: str
    surface_name: str
    url: str | None
    text: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary of all fields."""
        return {
            "doc_id": self.doc_id,
            "entity_id": self.entity_id,
            "doc_type": self.doc_type,
            "surface_name": self.surface_name,
            "url": self.url,
            "text": self.text,
        }


@dataclass(frozen=True)
class Condition:
    """One attribute test: ``attribute <op> value``.

    ``op`` is ``"eq"`` (equal), ``"ge"`` (at least) or ``"le"`` (at most).  The
    ordering operators are only meaningful for the integer attribute
    ``founded``.
    """

    attribute: str
    op: str
    value: str | int

    def __post_init__(self) -> None:
        if self.attribute not in _ATTRIBUTES:
            raise ValueError(f"unknown attribute {self.attribute!r}")
        if self.op not in _OPERATORS:
            raise ValueError(f"unknown operator {self.op!r}")
        is_year = isinstance(self.value, int) and not isinstance(self.value, bool)
        if self.attribute == "founded" and not is_year:
            raise ValueError("a condition on 'founded' needs an integer year")
        if self.attribute != "founded" and (self.op != "eq" or not isinstance(self.value, str)):
            raise ValueError(f"attribute {self.attribute!r} supports only 'eq' with a string")

    def holds(self, entity: CompanyEntity) -> bool:
        """Whether ``entity`` satisfies the condition."""
        actual = getattr(entity, self.attribute)
        if self.op == "eq":
            return bool(actual == self.value)
        if self.op == "ge":
            return bool(actual >= self.value)
        return bool(actual <= self.value)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary."""
        return {"attribute": self.attribute, "op": self.op, "value": self.value}


@dataclass(frozen=True)
class InformationNeed:
    """A conjunction of attribute conditions with its exact ground truth.

    Attributes
    ----------
    need_id:
        Short stable identifier, for example ``"robotics-germany"``.
    description:
        The need in words.
    conditions:
        All of them must hold for an entity to be relevant.
    truth:
        Ids of the entities that satisfy every condition.  This is the
        population whose size ``N`` the estimators try to recover.
    formulations:
        Query strings that express the need in different words, in a fixed
        order.  They are built from the synonym tables and paraphrase
        templates only, never from the truth set.
    """

    need_id: str
    description: str
    conditions: tuple[Condition, ...]
    truth: frozenset[str]
    formulations: tuple[str, ...]

    def matches(self, entity: CompanyEntity) -> bool:
        """Whether ``entity`` satisfies all conditions of the need."""
        return all(condition.holds(entity) for condition in self.conditions)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary; the truth set is written as a sorted list."""
        return {
            "need_id": self.need_id,
            "description": self.description,
            "conditions": [condition.to_dict() for condition in self.conditions],
            "truth": sorted(self.truth),
            "truth_size": len(self.truth),
            "formulations": list(self.formulations),
        }


@dataclass(frozen=True)
class Corpus:
    """Entities, their documents and the information needs defined over them.

    Attributes
    ----------
    seed:
        The seed the corpus was generated from.
    entities:
        All entities in generation order.
    documents:
        All documents; the documents of one entity are adjacent.
    needs:
        The information needs with ground truth and query formulations.
    """

    seed: int
    entities: tuple[CompanyEntity, ...]
    documents: tuple[Document, ...]
    needs: tuple[InformationNeed, ...]
    _entity_by_id: dict[str, CompanyEntity] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _index_cache: list[BM25Index] = field(
        init=False, repr=False, compare=False, default_factory=list
    )

    def __post_init__(self) -> None:
        self._entity_by_id.update((entity.entity_id, entity) for entity in self.entities)

    def index(self) -> BM25Index:
        """BM25 index over the document texts, in the order of :attr:`documents`.

        The index is built on first use with the default BM25 parameters and
        reused afterwards.
        """
        if not self._index_cache:
            self._index_cache.append(BM25Index([document.text for document in self.documents]))
        return self._index_cache[0]

    def need(self, need_id: str) -> InformationNeed:
        """Look up an information need by its id.

        Raises
        ------
        UnknownNeedError
            If no need has this id.
        """
        for need in self.needs:
            if need.need_id == need_id:
                return need
        known = ", ".join(need.need_id for need in self.needs)
        raise UnknownNeedError(f"unknown information need {need_id!r}; known ids: {known}")

    def entity(self, entity_id: str) -> CompanyEntity:
        """Look up an entity by its id.

        Raises
        ------
        MissingMassError
            If no entity has this id.
        """
        try:
            return self._entity_by_id[entity_id]
        except KeyError:
            raise MissingMassError(f"unknown entity id {entity_id!r}") from None


@dataclass(frozen=True)
class PassResult:
    """Outcome of one retrieval pass for one query formulation.

    Attributes
    ----------
    run:
        The pass as the estimators see it: one :class:`~missing_mass.records.Record`
        per matched document, in rank order, without entity ids.  ``run.cost``
        is the number of retrieved documents, that is the number of
        match-condition evaluations the pass required.
    entity_ids:
        True entity id of every matched document, aligned with
        ``run.records``.  An id repeats when several documents of one entity
        were retrieved.  This is ground truth for evaluating entity
        resolution and must not be shown to an estimator.
    n_retrieved:
        Number of documents BM25 returned (at most ``top_k``).
    n_matched_documents:
        Number of retrieved documents whose entity satisfies the need.
    """

    run: Run
    entity_ids: tuple[str, ...]
    n_retrieved: int
    n_matched_documents: int


def build_corpus(seed: int = DEFAULT_SEED, n_entities: int = 6000) -> Corpus:
    """Generate the replay corpus.

    Parameters
    ----------
    seed:
        Non-negative seed of the pseudo-random generator (the Mersenne Twister
        of the standard library).  The same seed and size give an identical
        corpus; neither the clock nor the iteration order of sets is involved.  The
        generator ignores the sign of an integer seed, so a negative seed is
        rejected instead of quietly repeating the corpus of its absolute value.
    n_entities:
        Number of entities, zero or more.

    Returns
    -------
    Corpus

    Raises
    ------
    TypeError
        If ``seed`` or ``n_entities`` is not an integer.
    ValueError
        If ``seed`` or ``n_entities`` is negative.

    Notes
    -----
    For each entity, independently:

    * industry is uniform over the 16 industries; country follows fixed
      weights (Germany 0.20 down to Mexico 0.03) and the city is uniform
      within the country;
    * founding year is ``1950 + floor(76 * U**0.6)`` with ``U`` uniform on
      (0, 1), capped at 2025, which puts about 22 % of the entities in 2015
      or later;
    * size is small / medium / large with probabilities 0.55 / 0.30 / 0.15 and
      ownership is family-owned / cooperative / listed / venture-backed with
      probabilities 0.35 / 0.15 / 0.15 / 0.35;
    * popularity ``p`` is standard lognormal;
    * the number of documents is ``1 + Binomial(3, p / (p + 1.5))``, and the
      target length of each document grows with ``min(1, p / 3)``, as does
      the chance that a document states the country, the founding year, the
      ownership and the size.

    The attributes are mutually independent, so the truth size of a
    conjunction is close to ``n_entities`` times the product of the marginal
    probabilities, with binomial sampling variation around it.  With the
    default seed and size the truth sizes of the built-in needs lie between
    60 and 600; for other values of ``n_entities`` they scale proportionally,
    and for other seeds the smallest needs can fall slightly outside that
    range.

    Names are unique.  They have two or three words; only when the name
    space is exhausted (several hundred thousand entities) is a serial number
    appended as a further word.
    """
    for label, value in (("seed", seed), ("n_entities", n_entities)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if n_entities < 0:
        raise ValueError(f"n_entities must be non-negative, got {n_entities}")

    rng = random.Random(seed)
    entities = _generate_entities(rng, n_entities)
    documents: list[Document] = []
    for entity in entities:
        documents.extend(_generate_documents(rng, entity, len(documents)))
    needs = tuple(_build_need(spec, entities) for spec in _NEED_SPECS)
    return Corpus(seed=seed, entities=tuple(entities), documents=tuple(documents), needs=needs)


def run_pass(
    corpus: Corpus,
    index: BM25Index,
    need: InformationNeed,
    formulation: str,
    top_k: int = 200,
) -> PassResult:
    """Run one query formulation and keep the retrieved documents that match the need.

    The pass has two steps, mirroring an entity-discovery pipeline:

    1. *Retrieval.*  The ``top_k`` best documents for ``formulation`` under
       BM25 are the candidates.
    2. *Match-condition evaluation.*  A candidate is kept when the entity it
       describes satisfies the need.  In a real pipeline this step is a
       fallible judgement on the document; here it is evaluated on the
       entity's attributes and is therefore exact by construction: a pass
       never contains a false positive, and every miss is a retrieval miss.

    Each kept document becomes one record carrying what that document shows:
    its surface name, its URL if the document type has one, and the city as
    location.  ``Record.id`` is left as ``None`` so that the records have to
    go through entity resolution before capture histories can be formed.

    Parameters
    ----------
    corpus:
        The corpus the index was built from.
    index:
        ``corpus.index()`` or an index over the same document texts with
        other BM25 parameters.
    need:
        The information need that defines relevance.
    formulation:
        The query string; normally one of ``need.formulations``.
    top_k:
        Retrieval cut-off.  Zero or a negative value gives an empty pass.

    Returns
    -------
    PassResult

    Raises
    ------
    TypeError
        If ``corpus``, ``index``, ``need`` or ``formulation`` has the wrong type.
    MissingMassError
        If ``index`` does not cover exactly the documents of ``corpus``, or if
        the conditions of ``need`` and its truth set disagree about the entity
        of a retrieved document.  The latter happens when the need was built
        from another corpus (entity ids are reused between corpora); the pass
        would otherwise contain false positives without any sign of it.
    """
    for label, value, expected in (
        ("corpus", corpus, Corpus),
        ("index", index, BM25Index),
        ("need", need, InformationNeed),
    ):
        if not isinstance(value, expected):
            raise TypeError(
                f"{label} must be an instance of {expected.__name__}, got {type(value).__name__}"
            )
    if index.n_documents != len(corpus.documents):
        raise MissingMassError(
            f"index covers {index.n_documents} documents but the corpus has "
            f"{len(corpus.documents)}; build the index with corpus.index()"
        )
    hits = index.search(formulation, top_k)
    records: list[Record] = []
    entity_ids: list[str] = []
    for doc_index, _score in hits:
        document = corpus.documents[doc_index]
        entity = corpus.entity(document.entity_id)
        matched = need.matches(entity)
        if matched != (document.entity_id in need.truth):
            raise MissingMassError(
                f"need {need.need_id!r} does not belong to this corpus: its conditions "
                f"{'hold' if matched else 'do not hold'} for entity {document.entity_id}, "
                "but its truth set says otherwise"
            )
        if not matched:
            continue
        records.append(
            Record(id=None, name=document.surface_name, url=document.url, location=entity.city)
        )
        entity_ids.append(document.entity_id)
    try:
        label = f"q{need.formulations.index(formulation):02d}"
    except ValueError:
        label = "adhoc"
    run = Run(run_id=f"{need.need_id}/{label}", records=tuple(records), cost=float(len(hits)))
    return PassResult(
        run=run,
        entity_ids=tuple(entity_ids),
        n_retrieved=len(hits),
        n_matched_documents=len(records),
    )


def write_corpus(corpus: Corpus, directory: str | Path) -> tuple[Path, Path, Path]:
    """Write the corpus as ``entities.jsonl``, ``documents.jsonl`` and ``needs.json``.

    The output is deterministic: keys are sorted, text is ASCII-escaped JSON
    in UTF-8 with ``\\n`` line endings, entities and documents keep corpus
    order and truth sets are sorted.  Writing the same corpus twice gives
    byte-identical files.  The directory is created if necessary and existing
    files of the same names are replaced.

    Returns
    -------
    tuple of pathlib.Path
        Paths of the three files, in the order given above.

    Raises
    ------
    TypeError
        If ``corpus`` is not a :class:`Corpus`.
    OSError
        If the directory cannot be created or a file cannot be written.
    """
    if not isinstance(corpus, Corpus):
        raise TypeError(f"corpus must be a Corpus, got {type(corpus).__name__}")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    entities_path = target / "entities.jsonl"
    documents_path = target / "documents.jsonl"
    needs_path = target / "needs.json"
    _write_text(entities_path, _jsonl(entity.to_dict() for entity in corpus.entities))
    _write_text(documents_path, _jsonl(document.to_dict() for document in corpus.documents))
    payload = {
        "seed": corpus.seed,
        "n_entities": len(corpus.entities),
        "n_documents": len(corpus.documents),
        "needs": [need.to_dict() for need in corpus.needs],
    }
    _write_text(needs_path, json.dumps(payload, sort_keys=True, indent=2) + "\n")
    return entities_path, documents_path, needs_path


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


def _weighted_choice(rng: random.Random, options: Sequence[tuple[str, float]]) -> str:
    """Draw one label with probability proportional to its weight."""
    total = sum(weight for _, weight in options)
    threshold = rng.random() * total
    cumulative = 0.0
    for label, weight in options:
        cumulative += weight
        if threshold < cumulative:
            return label
    return options[-1][0]


def _draw_name(rng: random.Random, industry: str) -> str:
    head = rng.choice(_NAME_HEADS) + rng.choice(_NAME_MIDDLES) + rng.choice(_NAME_ENDS)
    words = [head]
    if rng.random() < 0.3:
        words.append(rng.choice(_NAME_QUALIFIERS))
    if rng.random() < 0.5:
        words.append(rng.choice(INDUSTRIES[industry][1]))
    else:
        words.append(rng.choice(_GENERIC_TAILS))
    return " ".join(words)


def _generate_entities(rng: random.Random, n_entities: int) -> list[CompanyEntity]:
    industries = tuple(INDUSTRIES)
    country_weights = tuple((country, spec[0]) for country, spec in COUNTRIES.items())
    used_names: set[str] = set()
    entities: list[CompanyEntity] = []
    for number in range(1, n_entities + 1):
        industry = rng.choice(industries)
        country = _weighted_choice(rng, country_weights)
        city = rng.choice(COUNTRIES[country][1])
        founded = min(
            LAST_YEAR, FIRST_YEAR + int((LAST_YEAR - FIRST_YEAR + 1) * rng.random() ** 0.6)
        )
        size = _weighted_choice(rng, SIZES)
        ownership = _weighted_choice(rng, OWNERSHIPS)
        popularity = round(rng.lognormvariate(0.0, 1.0), 4)
        name = _draw_name(rng, industry)
        attempts = 0
        while name in used_names:
            attempts += 1
            name = _draw_name(rng, industry)
            if attempts >= 50:
                # The name space is finite; a serial number keeps very large
                # corpora unique without an unbounded search.
                name = f"{name} {number}"
        used_names.add(name)
        entities.append(
            CompanyEntity(
                entity_id=f"E{number:06d}",
                name=name,
                domain="-".join(tokenize(name)) + ".example",
                industry=industry,
                city=city,
                country=country,
                founded=founded,
                size=size,
                ownership=ownership,
                popularity=popularity,
            )
        )
    return entities


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _abbreviate(name: str) -> str:
    """Short form of a canonical name.

    Three-word names keep the last word and reduce the others to initials
    (``"Halvorsen Field Robotics"`` -> ``"HF Robotics"``).  Two-word names use
    a conventional abbreviation of the last word where one exists
    (``"Halvorsen Company"`` -> ``"Halvorsen Co"``) and otherwise drop it.
    """
    words = name.split()
    if len(words) >= 3:
        return "".join(word[0] for word in words[:-1]) + " " + words[-1]
    if len(words) == 2:
        short = _TAIL_ABBREVIATIONS.get(words[1])
        return f"{words[0]} {short}" if short else words[0]
    return name


def _surface_name(rng: random.Random, entity: CompanyEntity) -> str:
    suffix = COUNTRIES[entity.country][2]
    draw = rng.random()
    if draw < 0.40:
        return entity.name
    if draw < 0.65:
        return f"{entity.name} {suffix}"
    if draw < 0.75:
        return entity.name.upper()
    if draw < 0.80:
        return f"{entity.name.upper()} {suffix}"
    return _abbreviate(entity.name)


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def _founding_sentences(rng: random.Random, year: int) -> list[str]:
    decade = year - year % 10
    sentences = [
        rng.choice(
            (
                f"Founded in {year}.",
                f"Established {year}.",
                f"Serving customers since {year}.",
                f"Started in the {decade}s.",
            )
        )
    ]
    if rng.random() < 0.4:
        if year >= 2015:
            sentences.append(rng.choice(_YOUNG_SENTENCES))
        elif year <= 1990:
            sentences.append(rng.choice(_OLD_SENTENCES))
    return sentences


def _generate_documents(rng: random.Random, entity: CompanyEntity, offset: int) -> list[Document]:
    """Documents of one entity; ``offset`` is the number of documents made so far."""
    share = entity.popularity / (entity.popularity + 1.5)
    n_documents = 1 + sum(1 for _ in range(3) if rng.random() < share)
    chosen = set(rng.sample(DOCUMENT_TYPES, n_documents))
    richness = min(1.0, entity.popularity / 3.0)
    documents: list[Document] = []
    for doc_type in DOCUMENT_TYPES:
        if doc_type not in chosen:
            continue
        surface = _surface_name(rng, entity)
        url = f"https://{entity.domain}" if doc_type in _URL_TYPES else None
        text = _compose_text(rng, entity, doc_type, surface, url, richness)
        documents.append(
            Document(
                doc_id=f"D{offset + len(documents) + 1:07d}",
                entity_id=entity.entity_id,
                doc_type=doc_type,
                surface_name=surface,
                url=url,
                text=text,
            )
        )
    return documents


def _compose_text(
    rng: random.Random,
    entity: CompanyEntity,
    doc_type: str,
    surface: str,
    url: str | None,
    richness: float,
) -> str:
    phrasings = INDUSTRIES[entity.industry][0]
    first, second = rng.sample(phrasings, 2)
    use_second = rng.random() < 0.25 + 0.35 * richness
    noun = rng.choice(_NOUNS)
    with_country = rng.random() < 0.40 + 0.35 * richness
    place = f"{entity.city}, {entity.country}" if with_country else entity.city
    with_year = rng.random() < 0.55 + 0.30 * richness
    with_ownership = rng.random() < 0.45 + 0.35 * richness
    with_size = rng.random() < 0.35 + 0.35 * richness

    sentences: list[str] = []
    if doc_type == "profile":
        sentences.append(
            rng.choice(
                (
                    f"{surface} is {_article(first)} {first} {noun} based in {place}.",
                    f"{surface}: {first} from {place}.",
                    f"About {surface}, {_article(first)} {first} {noun} in {place}.",
                )
            )
        )
        if with_year:
            sentences.extend(_founding_sentences(rng, entity.founded))
        if with_ownership:
            sentences.append(rng.choice(_OWNERSHIP_SENTENCES[entity.ownership]))
        if with_size:
            sentences.append(rng.choice(_SIZE_SENTENCES[entity.size]))
        if use_second:
            sentences.append(f"Its work covers {second}.")
        sentences.append(f"Website: {url}")
    elif doc_type == "directory":
        sentences.append(f"{surface}. Category: {first}. Location: {place}.")
        if with_year:
            sentences.append(
                rng.choice((f"Established {entity.founded}.", f"Since {entity.founded}."))
            )
        if with_ownership:
            sentences.append(f"Ownership: {entity.ownership}.")
        if with_size:
            sentences.append(f"Size: {entity.size}.")
        if use_second:
            sentences.append(f"Also listed under {second}.")
        sentences.append(f"Web: {url}")
    elif doc_type == "news":
        sentences.append(
            f"{entity.city}: {surface}, {_article(first)} {first} {noun}, "
            f"{rng.choice(_NEWS_EVENTS)}."
        )
        if with_year:
            sentences.extend(_founding_sentences(rng, entity.founded))
        if with_ownership:
            sentences.append(rng.choice(_OWNERSHIP_SENTENCES[entity.ownership]))
        if with_country:
            label = second if use_second else first
            article = "the " if entity.country in _COUNTRIES_WITH_ARTICLE else ""
            sentences.append(
                f"It is one of several {label} businesses in {article}{entity.country}."
            )
        elif use_second:
            sentences.append(f"The {noun} is known locally for {second}.")
    else:
        sentences.append(
            rng.choice(
                (
                    f"We ordered from {surface} in {place} last month.",
                    f"Visited {surface} in {place} on a friend's advice.",
                    f"Review of {surface}, {place}.",
                )
            )
        )
        sentences.append(
            rng.choice(
                (
                    f"Good {first} is hard to find and this {noun} delivers.",
                    f"If you are looking for {first}, start here.",
                    f"One of the better choices for {first} in {entity.city}.",
                )
            )
        )
        if with_size:
            sentences.append(rng.choice(_SIZE_SENTENCES[entity.size]))
        if with_year and rng.random() < 0.5:
            sentences.extend(_founding_sentences(rng, entity.founded))
        if use_second:
            sentences.append(f"They are also known for {second}.")

    # Pad with neutral sentences up to a popularity-dependent target length,
    # never beyond the maximum.  The address line of a profile or listing
    # stays last.
    tail = [sentences.pop()] if url is not None else []
    target = MIN_DOCUMENT_TOKENS + int(45 * richness) + rng.randrange(0, 11)
    length = sum(len(tokenize(sentence)) for sentence in sentences + tail)
    for filler in rng.sample(_FILLERS[doc_type], len(_FILLERS[doc_type])):
        if length >= target:
            break
        extra = len(tokenize(filler))
        if length + extra <= MAX_DOCUMENT_TOKENS:
            sentences.append(filler)
            length += extra
    return " ".join(sentences + tail)


# ---------------------------------------------------------------------------
# Information needs
# ---------------------------------------------------------------------------

_NeedSpec = tuple[str, str, tuple[Condition, ...]]

_NEED_SPECS: tuple[_NeedSpec, ...] = (
    (
        "robotics-germany",
        "Robotics companies in Germany",
        (Condition("industry", "eq", "robotics"), Condition("country", "eq", "Germany")),
    ),
    (
        "coffee-recent",
        "Specialty coffee roasters founded in 2015 or later",
        (
            Condition("industry", "eq", "specialty coffee roasting"),
            Condition("founded", "ge", 2015),
        ),
    ),
    (
        "cooperative-canada",
        "Cooperatives in Canada",
        (Condition("ownership", "eq", "cooperative"), Condition("country", "eq", "Canada")),
    ),
    (
        "board-games-small",
        "Small board game publishers",
        (Condition("industry", "eq", "board game publishing"), Condition("size", "eq", "small")),
    ),
    (
        "bicycle-makers",
        "Bicycle manufacturers",
        (Condition("industry", "eq", "bicycle manufacturing"),),
    ),
    (
        "family-japan",
        "Family-owned companies in Japan",
        (Condition("ownership", "eq", "family-owned"), Condition("country", "eq", "Japan")),
    ),
    (
        "weather-venture",
        "Venture-backed weather analytics companies",
        (
            Condition("industry", "eq", "weather analytics"),
            Condition("ownership", "eq", "venture-backed"),
        ),
    ),
    (
        "large-united-states",
        "Large companies in the United States",
        (Condition("size", "eq", "large"), Condition("country", "eq", "United States")),
    ),
    (
        "bookbinding-old",
        "Bookbinders founded in 1990 or earlier",
        (Condition("industry", "eq", "bookbinding"), Condition("founded", "le", 1990)),
    ),
    (
        "listed-recent",
        "Listed companies founded in 2005 or later",
        (Condition("ownership", "eq", "listed"), Condition("founded", "ge", 2005)),
    ),
    (
        "venture-germany-recent",
        "Venture-backed companies in Germany founded in 2010 or later",
        (
            Condition("ownership", "eq", "venture-backed"),
            Condition("country", "eq", "Germany"),
            Condition("founded", "ge", 2010),
        ),
    ),
    (
        "furniture-family",
        "Family-owned furniture restorers",
        (
            Condition("industry", "eq", "furniture restoration"),
            Condition("ownership", "eq", "family-owned"),
        ),
    ),
)


def _query_fragments(condition: Condition) -> tuple[str, ...]:
    """Alternative query wordings for one condition, from the vocabulary tables only."""
    value = condition.value
    if condition.attribute == "industry":
        return INDUSTRIES[str(value)][0]
    if condition.attribute == "country":
        country = str(value)
        cities = COUNTRIES[country][1]
        return (
            country,
            f"in {country}",
            f"based in {country}",
            f"{country} {cities[0]} {cities[1]}",
            " ".join(cities),
        )
    if condition.attribute == "city":
        return (str(value), f"in {value}", f"based in {value}", f"located in {value}")
    if condition.attribute == "size":
        return _SIZE_QUERY_PHRASES[str(value)]
    if condition.attribute == "ownership":
        return _OWNERSHIP_QUERY_PHRASES[str(value)]
    year = int(value)
    if condition.op == "ge":
        years = " ".join(str(y) for y in range(year, min(LAST_YEAR, year + 11) + 1))
        decades = " ".join(f"{d}s" for d in range(year - year % 10, LAST_YEAR + 1, 10))
        return (
            f"founded since {year}",
            f"established {year} or later",
            "new recently founded",
            "young startup",
            f"founded {years}",
            f"started in the {decades}",
        )
    if condition.op == "le":
        decades = " ".join(f"{d}s" for d in range(FIRST_YEAR, year - year % 10 + 1, 10))
        return (
            f"founded before {year + 1}",
            "long established",
            "heritage decades of tradition",
            f"started in the {decades}",
            f"old established before {year + 1}",
        )
    return (f"founded in {year}", f"established {year}", f"since {year}", f"founded {year}")


def _block_length(position: int, n_options: int) -> int:
    """Rotation block length for the condition at ``position`` of a conjunction.

    Candidate ``i`` uses fragment ``(i + position * (i // B)) mod n_options``:
    the choice advances by one per candidate and by ``position`` more after
    every ``B`` candidates, which changes how the fragments of different
    conditions are paired.  For some ``B`` the extra step skips the same
    fragment in every block (``B = 3`` with four fragments in the second
    position never reaches the fourth one), so the result is the smallest
    ``B >= 3`` for which the first ``N_FORMULATIONS`` candidates reach every
    fragment.  ``B = n_options`` always qualifies when there are at most
    ``N_FORMULATIONS`` fragments, because the first ``B`` choices are then
    ``0, 1, ..., B - 1``.  With more fragments than candidates no block length
    can reach all of them and 3 is returned.
    """
    for block in range(3, max(3, n_options) + 1):
        reached = {(i + position * (i // block)) % n_options for i in range(N_FORMULATIONS)}
        if len(reached) == n_options:
            return block
    return 3


def _formulations(conditions: tuple[Condition, ...]) -> tuple[str, ...]:
    """Deterministic pool of distinct query strings for a conjunction.

    Candidate ``i`` takes, for condition ``j``, fragment number
    ``(i + j * (i // B_j)) mod (number of fragments)`` with the block length
    ``B_j`` of :func:`_block_length`, joins the fragments in forward order for
    even ``i`` and in reverse order for odd ``i``, and wraps them in
    paraphrase template ``i mod (number of templates)``.  The pool is the
    first ``N_FORMULATIONS`` distinct candidates.  Every fragment of every
    condition occurs in at least one formulation, provided no condition has
    more than ``N_FORMULATIONS`` fragments.
    """
    fragments = [_query_fragments(condition) for condition in conditions]
    blocks = [_block_length(j, len(options)) for j, options in enumerate(fragments)]
    result: list[str] = []
    seen: set[str] = set()
    for i in range(40 * N_FORMULATIONS):
        if len(result) >= N_FORMULATIONS:
            break
        parts = [
            options[(i + j * (i // blocks[j])) % len(options)]
            for j, options in enumerate(fragments)
        ]
        if i % 2:
            parts.reverse()
        query = _QUERY_TEMPLATES[i % len(_QUERY_TEMPLATES)].format(x=" ".join(parts))
        if query not in seen:
            seen.add(query)
            result.append(query)
    return tuple(result)


def _build_need(spec: _NeedSpec, entities: Sequence[CompanyEntity]) -> InformationNeed:
    need_id, description, conditions = spec
    truth = frozenset(
        entity.entity_id
        for entity in entities
        if all(condition.holds(entity) for condition in conditions)
    )
    return InformationNeed(
        need_id=need_id,
        description=description,
        conditions=conditions,
        truth=truth,
        formulations=_formulations(conditions),
    )


def _jsonl(rows: Any) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
