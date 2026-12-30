"""Tests for the offline replay corpus and the pass runner."""

from __future__ import annotations

import itertools
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from missing_mass.bench.corpus import (
    COUNTRIES,
    INDUSTRIES,
    CompanyEntity,
    Condition,
    Corpus,
    Document,
    InformationNeed,
    PassResult,
    UnknownNeedError,
    build_corpus,
    run_pass,
    write_corpus,
)
from missing_mass.bm25 import BM25Index, tokenize
from missing_mass.core import MissingMassError
from missing_mass.records import Record, Run


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return build_corpus()


@pytest.fixture(scope="module")
def index(corpus: Corpus) -> BM25Index:
    return corpus.index()


@pytest.fixture(scope="module")
def passes(corpus: Corpus, index: BM25Index) -> dict[str, list[PassResult]]:
    return {
        need.need_id: [run_pass(corpus, index, need, query) for query in need.formulations]
        for need in corpus.needs
    }


class TestDeterminism:
    def test_same_seed_gives_identical_corpus(self, corpus: Corpus, tmp_path: Path) -> None:
        again = build_corpus()
        assert again == corpus
        assert again.entities == corpus.entities
        assert again.documents == corpus.documents
        assert again.needs == corpus.needs
        first = write_corpus(corpus, tmp_path / "a")
        second = write_corpus(again, tmp_path / "b")
        for left, right in zip(first, second, strict=True):
            assert left.read_bytes() == right.read_bytes()

    def test_different_seed_differs(self, corpus: Corpus) -> None:
        other = build_corpus(seed=7, n_entities=300)
        same_size = build_corpus(n_entities=300)
        assert other.entities != same_size.entities
        assert other.documents != same_size.documents
        assert [e.name for e in other.entities] != [e.name for e in same_size.entities]
        assert other.seed == 7
        assert same_size.seed == corpus.seed

    def test_build_time(self) -> None:
        start = time.perf_counter()
        built = build_corpus(seed=3)
        elapsed = time.perf_counter() - start
        assert len(built.entities) == 6000
        assert elapsed < 5.0


class TestEntities:
    def test_count_and_identifiers(self, corpus: Corpus) -> None:
        assert len(corpus.entities) == 6000
        assert all(isinstance(entity, CompanyEntity) for entity in corpus.entities)
        assert [e.entity_id for e in corpus.entities] == [f"E{i:06d}" for i in range(1, 6001)]
        assert corpus.entity("E000001") is corpus.entities[0]

    def test_names_and_domains_are_unique(self, corpus: Corpus) -> None:
        names = [entity.name for entity in corpus.entities]
        assert len(set(names)) == len(names)
        assert all(2 <= len(name.split()) <= 3 for name in names)
        domains = [entity.domain for entity in corpus.entities]
        assert len(set(domains)) == len(domains)
        for entity in corpus.entities[:200]:
            assert entity.domain == "-".join(entity.name.lower().split()) + ".example"

    def test_attribute_coverage(self, corpus: Corpus) -> None:
        entities = corpus.entities
        assert {e.industry for e in entities} == set(INDUSTRIES)
        assert len(INDUSTRIES) == 16
        assert {e.country for e in entities} == set(COUNTRIES)
        assert len(COUNTRIES) == 12
        all_cities = {city for _, cities, _ in COUNTRIES.values() for city in cities}
        assert 38 <= len(all_cities) <= 42
        assert {e.city for e in entities} == all_cities
        assert all(e.city in COUNTRIES[e.country][1] for e in entities)
        assert {e.size for e in entities} == {"small", "medium", "large"}
        assert {e.ownership for e in entities} == {
            "family-owned",
            "cooperative",
            "listed",
            "venture-backed",
        }
        years = [e.founded for e in entities]
        assert min(years) >= 1950
        assert max(years) == 2025
        assert min(years) <= 1955

    def test_industry_vocabulary(self) -> None:
        for phrasings, tails in INDUSTRIES.values():
            assert 4 <= len(phrasings) <= 6
            assert len(set(phrasings)) == len(phrasings)
            assert tails

    def test_popularity_is_lognormal_like(self, corpus: Corpus) -> None:
        popularity = [e.popularity for e in corpus.entities]
        assert min(popularity) > 0.0
        # Standard lognormal: median 1, mean exp(1/2) = 1.65.
        assert statistics.median(popularity) == pytest.approx(1.0, abs=0.1)
        assert statistics.fmean(popularity) == pytest.approx(1.65, abs=0.2)


class TestDocuments:
    def test_between_one_and_four_documents_per_entity(self, corpus: Corpus) -> None:
        per_entity = Counter(document.entity_id for document in corpus.documents)
        assert set(per_entity) == {entity.entity_id for entity in corpus.entities}
        assert set(per_entity.values()) == {1, 2, 3, 4}
        types: dict[str, list[str]] = defaultdict(list)
        for document in corpus.documents:
            types[document.entity_id].append(document.doc_type)
        assert all(len(set(kinds)) == len(kinds) for kinds in types.values())
        assert {d.doc_type for d in corpus.documents} == {"profile", "directory", "news", "review"}

    def test_identifiers_follow_corpus_order(self, corpus: Corpus) -> None:
        assert all(isinstance(document, Document) for document in corpus.documents)
        assert [d.doc_id for d in corpus.documents] == [
            f"D{i:07d}" for i in range(1, len(corpus.documents) + 1)
        ]

    def test_length_bounds(self, corpus: Corpus) -> None:
        lengths = [len(tokenize(document.text)) for document in corpus.documents]
        assert min(lengths) >= 15
        assert max(lengths) <= 80
        assert max(lengths) - min(lengths) >= 50

    def test_popular_entities_get_more_and_longer_documents(self, corpus: Corpus) -> None:
        ranked = sorted(corpus.entities, key=lambda e: e.popularity)
        low = {e.entity_id for e in ranked[:1500]}
        high = {e.entity_id for e in ranked[-1500:]}
        low_lengths = [len(tokenize(d.text)) for d in corpus.documents if d.entity_id in low]
        high_lengths = [len(tokenize(d.text)) for d in corpus.documents if d.entity_id in high]
        assert len(high_lengths) > 1.5 * len(low_lengths)
        assert statistics.fmean(high_lengths) > statistics.fmean(low_lengths) + 15

    def test_surface_name_and_url(self, corpus: Corpus) -> None:
        for document in corpus.documents:
            entity = corpus.entity(document.entity_id)
            assert document.surface_name in document.text
            assert entity.city in document.text
            if document.doc_type in {"profile", "directory"}:
                assert document.url == f"https://{entity.domain}"
                assert document.url in document.text
            else:
                assert document.url is None
                assert ".example" not in document.text

    def test_surface_names_vary(self, corpus: Corpus) -> None:
        by_entity: dict[str, set[str]] = defaultdict(set)
        for document in corpus.documents:
            by_entity[document.entity_id].add(document.surface_name)
        assert sum(1 for names in by_entity.values() if len(names) > 1) > 1500
        canonical = {e.entity_id: e.name for e in corpus.entities}
        surfaces = [(canonical[d.entity_id], d.surface_name) for d in corpus.documents]
        assert any(surface == name for name, surface in surfaces)
        assert any(surface == name.upper() for name, surface in surfaces)
        assert any(
            surface.startswith(name + " ") and surface.endswith(COUNTRIES[e.country][2])
            for e in corpus.entities[:300]
            for name, surface in [(e.name, s) for s in by_entity[e.entity_id]]
        )
        assert any(len(surface) < len(name) for name, surface in surfaces)

    def test_a_document_mentions_only_its_own_entity(self, corpus: Corpus) -> None:
        names = {entity.name: entity.entity_id for entity in corpus.entities}
        for document in corpus.documents[::97]:
            mentioned = {eid for name, eid in names.items() if name in document.text}
            assert mentioned <= {document.entity_id}

    def test_vocabulary_varies_between_documents(self, corpus: Corpus) -> None:
        robotics = {e.entity_id for e in corpus.entities if e.industry == "robotics"}
        texts = [d.text.lower() for d in corpus.documents if d.entity_id in robotics]
        phrasings = INDUSTRIES["robotics"][0]
        used = [sum(1 for phrase in phrasings if phrase in text) for text in texts]
        assert min(used) >= 1
        assert max(used) <= 3
        for phrase in phrasings:
            share = sum(1 for text in texts if phrase in text) / len(texts)
            assert 0.1 < share < 0.6
        germany = {e.entity_id for e in corpus.entities if e.country == "Germany"}
        german_texts = [d.text for d in corpus.documents if d.entity_id in germany]
        share = sum(1 for text in german_texts if "Germany" in text) / len(german_texts)
        assert 0.3 < share < 0.8
        joined = " ".join(d.text for d in corpus.documents[:3000])
        for marker in ("Founded in ", "Established ", "since ", "Started in the "):
            assert marker in joined


class TestNeeds:
    def test_number_and_identifiers(self, corpus: Corpus) -> None:
        assert len(corpus.needs) >= 8
        ids = [need.need_id for need in corpus.needs]
        assert len(set(ids)) == len(ids)
        for need in corpus.needs:
            assert isinstance(need, InformationNeed)
            assert corpus.need(need.need_id) is need
            assert need.description

    def test_truth_sizes(self, corpus: Corpus) -> None:
        sizes = [len(need.truth) for need in corpus.needs]
        assert all(60 <= size <= 600 for size in sizes), sizes
        assert max(sizes) >= 3 * min(sizes)

    def test_truth_is_the_enumerated_predicate(self, corpus: Corpus) -> None:
        for need in corpus.needs:
            assert need.truth == {e.entity_id for e in corpus.entities if need.matches(e)}
        expected = {
            e.entity_id
            for e in corpus.entities
            if e.industry == "robotics" and e.country == "Germany"
        }
        assert corpus.need("robotics-germany").truth == expected
        expected = {
            e.entity_id
            for e in corpus.entities
            if e.industry == "specialty coffee roasting" and e.founded >= 2015
        }
        assert corpus.need("coffee-recent").truth == expected
        expected = {
            e.entity_id
            for e in corpus.entities
            if e.industry == "bookbinding" and e.founded <= 1990
        }
        assert corpus.need("bookbinding-old").truth == expected
        expected = {
            e.entity_id
            for e in corpus.entities
            if e.ownership == "cooperative" and e.country == "Canada"
        }
        assert corpus.need("cooperative-canada").truth == expected

    def test_formulations(self, corpus: Corpus) -> None:
        for need in corpus.needs:
            assert len(need.formulations) >= 12
            assert len(set(need.formulations)) == len(need.formulations)
            assert all(tokenize(query) for query in need.formulations)
        coffee = corpus.need("coffee-recent").formulations
        for phrase in INDUSTRIES["specialty coffee roasting"][0]:
            assert any(phrase in query for query in coffee)

    def test_every_query_fragment_is_used(self, corpus: Corpus) -> None:
        from missing_mass.bench.corpus import _query_fragments

        for need in corpus.needs:
            for condition in need.conditions:
                for fragment in _query_fragments(condition):
                    assert any(fragment in query for query in need.formulations), (
                        need.need_id,
                        fragment,
                    )
        # With a fixed block length of 3 the fourth phrasing of a four-phrasing
        # condition in second position was never reached.
        assert any("small independent" in q for q in corpus.need("board-games-small").formulations)
        assert any(
            "backed by venture capital" in q for q in corpus.need("weather-venture").formulations
        )
        assert any(
            "owned by the founding family" in q
            for q in corpus.need("furniture-family").formulations
        )

    def test_block_length_reaches_every_fragment(self) -> None:
        from missing_mass.bench.corpus import N_FORMULATIONS, _block_length

        assert _block_length(0, 5) == 3
        assert _block_length(1, 5) == 3
        assert _block_length(1, 4) == 4
        for position in range(6):
            for n_options in range(1, N_FORMULATIONS + 1):
                block = _block_length(position, n_options)
                assert block >= 3
                reached = {(i + position * (i // block)) % n_options for i in range(N_FORMULATIONS)}
                assert reached == set(range(n_options)), (position, n_options)
        assert _block_length(1, N_FORMULATIONS + 5) == 3

    def test_unknown_need(self, corpus: Corpus) -> None:
        with pytest.raises(UnknownNeedError, match="no-such-need"):
            corpus.need("no-such-need")
        with pytest.raises(MissingMassError):
            corpus.need("")
        with pytest.raises(KeyError):
            corpus.need("another")
        with pytest.raises(MissingMassError, match="unknown entity"):
            corpus.entity("E999999")

    def test_condition_validation(self) -> None:
        with pytest.raises(ValueError, match="unknown attribute"):
            Condition("colour", "eq", "red")
        with pytest.raises(ValueError, match="unknown operator"):
            Condition("founded", "gt", 2000)
        with pytest.raises(ValueError, match="integer year"):
            Condition("founded", "ge", "2000")
        with pytest.raises(ValueError, match="only 'eq'"):
            Condition("country", "ge", "Canada")
        entity = build_corpus(n_entities=1).entities[0]
        assert Condition("founded", "eq", entity.founded).holds(entity)
        assert Condition("founded", "ge", 1950).holds(entity)
        assert not Condition("founded", "le", 1949).holds(entity)
        assert Condition("city", "eq", entity.city).holds(entity)


class TestPasses:
    def test_matched_candidates_are_in_the_truth(
        self, corpus: Corpus, passes: dict[str, list[PassResult]]
    ) -> None:
        cities = {entity.city for entity in corpus.entities}
        for need in corpus.needs:
            for query, result in zip(need.formulations, passes[need.need_id], strict=True):
                assert isinstance(result.run, Run)
                assert set(result.entity_ids) <= need.truth
                assert 0 < result.n_matched_documents <= result.n_retrieved <= 200
                assert len(result.run.records) == len(result.entity_ids)
                assert result.n_matched_documents == len(result.entity_ids)
                assert result.run.cost == float(result.n_retrieved)
                assert result.run.run_id == f"{need.need_id}/q{need.formulations.index(query):02d}"
                for record, entity_id in zip(result.run.records, result.entity_ids, strict=True):
                    assert isinstance(record, Record)
                    assert record.id is None
                    assert record.name
                    assert record.count == 1
                    assert record.location == corpus.entity(entity_id).city
                    assert record.location in cities
                    assert record.url in (None, f"https://{corpus.entity(entity_id).domain}")

    def test_records_show_the_document_surface_name(self, corpus: Corpus, index: BM25Index) -> None:
        need = corpus.need("bicycle-makers")
        query = need.formulations[0]
        result = run_pass(corpus, index, need, query, top_k=50)
        expected = [
            corpus.documents[doc]
            for doc, _ in index.search(query, 50)
            if corpus.documents[doc].entity_id in need.truth
        ]
        assert [r.name for r in result.run.records] == [d.surface_name for d in expected]
        assert [r.url for r in result.run.records] == [d.url for d in expected]
        assert result.entity_ids == tuple(d.entity_id for d in expected)
        assert any(r.url is None for r in result.run.records)
        assert any(r.url is not None for r in result.run.records)

    def test_passes_overlap_but_are_not_identical(
        self, corpus: Corpus, passes: dict[str, list[PassResult]]
    ) -> None:
        for need in corpus.needs:
            found = [frozenset(result.entity_ids) for result in passes[need.need_id]]
            assert len(set(found)) >= 12
            pairs = list(itertools.combinations(found, 2))
            jaccard = [len(a & b) / len(a | b) for a, b in pairs]
            assert sum(1 for value in jaccard if value > 0.0) >= len(pairs) // 2
            assert 0.05 < statistics.fmean(jaccard) < 0.95
            assert len(frozenset().union(*found)) > max(len(entities) for entities in found)

    def test_one_entity_can_be_matched_through_several_documents(
        self, passes: dict[str, list[PassResult]]
    ) -> None:
        repeats = [
            len(result.entity_ids) - len(set(result.entity_ids))
            for results in passes.values()
            for result in results
        ]
        assert max(repeats) > 0

    def test_single_pass_recall_is_incomplete(
        self, corpus: Corpus, passes: dict[str, list[PassResult]]
    ) -> None:
        large = [need for need in corpus.needs if len(need.truth) >= 200]
        assert len(large) >= 3
        for need in large:
            for result in passes[need.need_id]:
                assert len(set(result.entity_ids)) / len(need.truth) < 0.6
        for need in corpus.needs:
            best = max(len(set(r.entity_ids)) for r in passes[need.need_id])
            assert best / len(need.truth) < 0.85

    def test_recall_grows_with_the_cut_off(self, corpus: Corpus, index: BM25Index) -> None:
        need = corpus.need("robotics-germany")
        query = need.formulations[0]
        found = [
            len(set(run_pass(corpus, index, need, query, top_k=k).entity_ids))
            for k in (10, 50, 200, 1000)
        ]
        assert found == sorted(found)
        assert found[0] < found[-1]

    def test_degenerate_arguments(self, corpus: Corpus, index: BM25Index) -> None:
        need = corpus.needs[0]
        for top_k in (0, -5):
            empty = run_pass(corpus, index, need, need.formulations[0], top_k=top_k)
            assert empty.run.records == ()
            assert empty.entity_ids == ()
            assert empty.n_retrieved == 0
            assert empty.n_matched_documents == 0
        for query in ("", "?!", "zzzunknownword"):
            nothing = run_pass(corpus, index, need, query)
            assert nothing.n_retrieved == 0
            assert nothing.run.records == ()
            assert nothing.run.run_id == f"{need.need_id}/adhoc"
        adhoc = run_pass(corpus, index, need, "robots Berlin", top_k=20)
        assert adhoc.n_retrieved == 20
        assert set(adhoc.entity_ids) <= need.truth

    def test_index_must_match_the_corpus(self, corpus: Corpus) -> None:
        wrong = BM25Index(["a single unrelated document"])
        with pytest.raises(MissingMassError, match="index covers 1 documents"):
            run_pass(corpus, wrong, corpus.needs[0], "robotics")

    def test_wrong_argument_types_are_named(
        self, corpus: Corpus, index: BM25Index, tmp_path: Path
    ) -> None:
        need = corpus.needs[0]
        with pytest.raises(TypeError, match="corpus must be an instance of Corpus"):
            run_pass(None, index, need, "robotics")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="index must be an instance of BM25Index"):
            run_pass(corpus, None, need, "robotics")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="need must be an instance of InformationNeed"):
            run_pass(corpus, index, need.need_id, "robotics")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="text must be a str"):
            run_pass(corpus, index, need, None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="top_k must be an integer"):
            run_pass(corpus, index, need, "robotics", top_k=2.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="corpus must be a Corpus"):
            write_corpus([], tmp_path)  # type: ignore[arg-type]
        assert list(tmp_path.iterdir()) == []

    def test_need_from_another_corpus_is_rejected(self) -> None:
        # Entity ids are reused between corpora, so the truth set of a need built
        # elsewhere names unrelated entities; such a pass must not be returned.
        first = build_corpus(seed=1, n_entities=800)
        second = build_corpus(seed=2, n_entities=800)
        foreign = second.need("bicycle-makers")
        assert foreign.truth != first.need("bicycle-makers").truth
        with pytest.raises(MissingMassError, match="does not belong to this corpus"):
            run_pass(first, first.index(), foreign, foreign.formulations[0])

    def test_hand_built_need_with_consistent_truth(self, corpus: Corpus, index: BM25Index) -> None:
        conditions = (Condition("city", "eq", "Berlin"), Condition("size", "eq", "large"))
        truth = frozenset(
            e.entity_id for e in corpus.entities if e.city == "Berlin" and e.size == "large"
        )
        need = InformationNeed(
            need_id="large-berlin",
            description="Large companies in Berlin",
            conditions=conditions,
            truth=truth,
            formulations=("large employer Berlin",),
        )
        result = run_pass(corpus, index, need, "large employer Berlin")
        assert result.run.run_id == "large-berlin/q00"
        assert 0 < result.n_matched_documents < result.n_retrieved == 200
        assert set(result.entity_ids) <= truth
        assert all(record.location == "Berlin" for record in result.run.records)

    def test_index_is_cached_and_covers_all_documents(
        self, corpus: Corpus, index: BM25Index
    ) -> None:
        assert corpus.index() is index
        assert index.n_documents == len(corpus.documents)
        assert 30.0 < index.avg_length < 60.0


class TestSmallAndInvalidInput:
    def test_empty_corpus(self, tmp_path: Path) -> None:
        empty = build_corpus(n_entities=0)
        assert empty.entities == ()
        assert empty.documents == ()
        assert len(empty.needs) >= 8
        assert all(need.truth == frozenset() for need in empty.needs)
        result = run_pass(empty, empty.index(), empty.needs[0], empty.needs[0].formulations[0])
        assert result.n_retrieved == 0
        assert result.run.records == ()
        paths = write_corpus(empty, tmp_path)
        assert paths[0].read_text() == ""
        assert paths[1].read_text() == ""
        assert json.loads(paths[2].read_text())["n_entities"] == 0

    @pytest.mark.parametrize("n_entities", [1, 2, 37])
    def test_small_corpora(self, n_entities: int) -> None:
        small = build_corpus(seed=11, n_entities=n_entities)
        assert len(small.entities) == n_entities
        assert n_entities <= len(small.documents) <= 4 * n_entities
        for need in small.needs:
            result = run_pass(small, small.index(), need, need.formulations[0])
            assert set(result.entity_ids) <= need.truth

    def test_names_stay_unique_when_the_name_space_is_exhausted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from missing_mass.bench import corpus as module

        monkeypatch.setattr(module, "_NAME_HEADS", ["Hal"])
        monkeypatch.setattr(module, "_NAME_MIDDLES", ("da",))
        monkeypatch.setattr(module, "_NAME_ENDS", ["sen"])
        monkeypatch.setattr(module, "_NAME_QUALIFIERS", ("Field",))
        monkeypatch.setattr(module, "_GENERIC_TAILS", ("Works",))
        crowded = build_corpus(seed=1, n_entities=400)
        assert len({entity.name for entity in crowded.entities}) == 400
        assert len({entity.domain for entity in crowded.entities}) == 400
        lengths = [len(tokenize(document.text)) for document in crowded.documents]
        assert 15 <= min(lengths) <= max(lengths) <= 80

    def test_invalid_arguments(self) -> None:
        with pytest.raises(ValueError, match="n_entities must be non-negative"):
            build_corpus(n_entities=-1)
        # random.Random(-1) is the same generator as random.Random(1); two seeds
        # must not give the same corpus.
        with pytest.raises(ValueError, match="seed must be non-negative"):
            build_corpus(seed=-1, n_entities=5)
        assert build_corpus(seed=0, n_entities=5).entities != build_corpus(1, 5).entities
        with pytest.raises(TypeError, match="n_entities must be an int"):
            build_corpus(n_entities=10.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="seed must be an int"):
            build_corpus(seed="abc")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            build_corpus(n_entities=True)


class TestWriteCorpus:
    def test_files_and_content(self, corpus: Corpus, tmp_path: Path) -> None:
        entities_path, documents_path, needs_path = write_corpus(corpus, tmp_path / "out" / "x")
        assert entities_path.name == "entities.jsonl"
        assert documents_path.name == "documents.jsonl"
        assert needs_path.name == "needs.json"

        entity_rows = [json.loads(line) for line in entities_path.read_text().splitlines()]
        assert len(entity_rows) == len(corpus.entities)
        assert entity_rows[0] == corpus.entities[0].to_dict()
        assert set(entity_rows[0]) == {
            "entity_id",
            "name",
            "domain",
            "industry",
            "city",
            "country",
            "founded",
            "size",
            "ownership",
            "popularity",
        }

        document_rows = [json.loads(line) for line in documents_path.read_text().splitlines()]
        assert len(document_rows) == len(corpus.documents)
        assert document_rows[-1] == corpus.documents[-1].to_dict()

        payload = json.loads(needs_path.read_text())
        assert payload["seed"] == corpus.seed
        assert payload["n_documents"] == len(corpus.documents)
        assert [need["need_id"] for need in payload["needs"]] == [n.need_id for n in corpus.needs]
        for written, need in zip(payload["needs"], corpus.needs, strict=True):
            assert written["truth"] == sorted(need.truth)
            assert written["truth_size"] == len(need.truth)
            assert written["formulations"] == list(need.formulations)
            assert len(written["conditions"]) == len(need.conditions)

    def test_rewriting_is_idempotent(self, tmp_path: Path) -> None:
        small = build_corpus(n_entities=120)
        first = [path.read_bytes() for path in write_corpus(small, tmp_path)]
        second = [path.read_bytes() for path in write_corpus(small, str(tmp_path))]
        assert first == second
        assert all(b"\r" not in blob for blob in first)
