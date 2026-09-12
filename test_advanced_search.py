import threading

import pytest

from search_engine import InvertedIndex, _levenshtein


@pytest.fixture
def bool_index():
    idx = InvertedIndex()
    idx.add_document("cats_only", "Cats are independent animals that sleep most of the day.")
    idx.add_document("dogs_only", "Dogs are loyal companions bred for herding and guarding.")
    idx.add_document("both", "Some households have both cats and dogs living together.")
    idx.add_document("neither", "Fish tanks require regular cleaning and filtration.")
    return idx


# ---------- boolean: AND ----------

def test_and_requires_both_terms(bool_index):
    results = bool_index.search("cats AND dogs")
    ids = {r["doc_id"] for r in results}
    assert ids == {"both"}


def test_and_is_case_insensitive(bool_index):
    results_upper = bool_index.search("cats AND dogs")
    results_lower = bool_index.search("cats and dogs")
    assert {r["doc_id"] for r in results_upper} == {r["doc_id"] for r in results_lower}


def test_plain_multiword_query_is_not_boolean_mode(bool_index):
    # No operators/quotes/negation -> falls back to ranked OR, matching
    # the original (pre-boolean) behavior exactly.
    detailed = bool_index.search_detailed("cats dogs")
    assert detailed["mode"] == "ranked"
    ids = {r["doc_id"] for r in detailed["results"]}
    assert ids == {"cats_only", "dogs_only", "both"}


# ---------- boolean: OR ----------

def test_or_matches_either_term(bool_index):
    results = bool_index.search("cats OR fish")
    ids = {r["doc_id"] for r in results}
    assert ids == {"cats_only", "both", "neither"}


# ---------- boolean: NOT / minus prefix ----------

def test_not_excludes_term(bool_index):
    results = bool_index.search("cats NOT dogs")
    ids = {r["doc_id"] for r in results}
    assert ids == {"cats_only"}


def test_minus_prefix_excludes_term(bool_index):
    results = bool_index.search("cats -dogs")
    ids = {r["doc_id"] for r in results}
    assert ids == {"cats_only"}


def test_leading_negation_with_no_positive_term(bool_index):
    # "-fish" alone means "everything that doesn't mention fish"
    results = bool_index.search("-fish")
    ids = {r["doc_id"] for r in results}
    assert ids == {"cats_only", "dogs_only", "both"}


def test_boolean_mode_detected_for_negation(bool_index):
    detailed = bool_index.search_detailed("cats -dogs")
    assert detailed["mode"] == "boolean"


# ---------- phrase search ----------

@pytest.fixture
def phrase_index():
    idx = InvertedIndex()
    idx.add_document("d1", "The state of the art in machine learning has advanced rapidly.")
    idx.add_document("d2", "Machine parts and learning materials were shipped separately.")
    idx.add_document("d3", "Nothing relevant is mentioned here at all.")
    return idx


def test_phrase_matches_exact_adjacency(phrase_index):
    results = phrase_index.search('"machine learning"')
    ids = {r["doc_id"] for r in results}
    assert ids == {"d1"}


def test_phrase_does_not_match_scattered_words(phrase_index):
    # d2 contains "machine" and "learning" but not adjacent in that order
    results = phrase_index.search('"machine learning"')
    ids = {r["doc_id"] for r in results}
    assert "d2" not in ids


def test_phrase_with_stop_words_matches_literally(phrase_index):
    # "state of the art" includes stop words ("of", "the") that must
    # appear in exact position for a match.
    results = phrase_index.search('"state of the art"')
    ids = {r["doc_id"] for r in results}
    assert ids == {"d1"}


def test_phrase_combined_with_and(phrase_index):
    results = phrase_index.search('"machine learning" AND advanced')
    ids = {r["doc_id"] for r in results}
    assert ids == {"d1"}


def test_phrase_search_detects_boolean_mode(phrase_index):
    detailed = phrase_index.search_detailed('"machine learning"')
    assert detailed["mode"] == "boolean"


def test_nonexistent_phrase_returns_empty(phrase_index):
    assert phrase_index.search('"unicorns in space"') == []


# ---------- typo tolerance ----------

def test_levenshtein_basic_cases():
    assert _levenshtein("cat", "cat") == 0
    assert _levenshtein("cat", "bat") == 1
    assert _levenshtein("cat", "") == 3
    assert _levenshtein("", "cat") == 3
    assert _levenshtein("kitten", "sitting") == 3


def test_typo_falls_back_to_closest_term():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are wonderful independent animals")
    results = idx.search("catz")  # one-letter typo
    ids = {r["doc_id"] for r in results}
    assert ids == {"d1"}


def test_typo_correction_is_reported(bool_index):
    detailed = bool_index.search_detailed("catz")
    assert "catz" in detailed["corrected_terms"]
    assert "cats" in detailed["corrected_terms"]["catz"]


def test_no_fuzzy_match_beyond_threshold_returns_empty():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are wonderful")
    # "xyzabc" is far from every vocab term - should not force a match
    assert idx.search("xyzabc") == []


def test_typo_tolerance_works_inside_boolean_query(bool_index):
    detailed = bool_index.search_detailed("catz AND dogs")
    ids = {r["doc_id"] for r in detailed["results"]}
    assert ids == {"both"}
    assert detailed["mode"] == "boolean"


# ---------- snippet coverage ----------

def test_snippet_shows_both_terms_when_they_are_far_apart():
    idx = InvertedIndex()
    # "dogs" appears at word 0, "cats" doesn't show up until word 17 —
    # a naive "window around the first hit" snippet would miss "cats"
    # entirely even though the doc genuinely matches an AND query.
    idx.add_document(
        "d1",
        "Dogs are loyal companions bred over thousands of years for tasks "
        "like herding, hunting, and guarding. Unlike cats, most dogs "
        "thrive on human attention.",
    )
    detailed = idx.search_detailed("cats AND dogs")
    assert len(detailed["results"]) == 1
    snippet = detailed["results"][0]["snippet"].lower()
    assert "cats" in snippet
    assert "dogs" in snippet


# ---------- term occurrence counts ----------

def test_result_reports_per_term_occurrence_counts():
    idx = InvertedIndex()
    idx.add_document("d1", "cats cats cats dogs")
    result = idx.search("cats dogs")[0]
    assert result["term_counts"] == {"cats": 3, "dogs": 1}
    assert result["total_matches"] == 4


def test_term_counts_only_include_terms_actually_present():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are great")
    idx.add_document("d2", "dogs are loyal")
    # OR query - d1 has no "dogs", so term_counts for d1 shouldn't
    # mention it at all.
    results = {r["doc_id"]: r for r in idx.search("cats OR dogs")}
    assert results["d1"]["term_counts"] == {"cats": 1}
    assert results["d2"]["term_counts"] == {"dogs": 1}


def test_term_counts_reflect_fuzzy_corrected_term():
    idx = InvertedIndex()
    idx.add_document("d1", "cats cats are great")
    result = idx.search("catz")[0]  # typo, resolves to "cats"
    assert result["term_counts"] == {"cats": 2}


# ---------- browse: every document, always ----------

@pytest.fixture
def browse_index():
    idx = InvertedIndex()
    idx.add_document("cats_lots", "cats cats cats are wonderful independent animals")
    idx.add_document("cats_once", "a single cat wandered by the house")
    idx.add_document("dogs_only", "dogs are loyal and love to play fetch")
    idx.add_document("neither", "the weather today is sunny and warm")
    return idx


def test_browse_puts_real_match_first_then_fills_with_fallback_entries(browse_index):
    # Only "cats_lots" actually contains "cats". With a 4-document
    # corpus and default limit=5, the page should still come back full:
    # the real match first, then the rest of the corpus ranked by
    # closeness as filler - never just the one match on its own.
    result = browse_index.browse("cats")
    assert result["result_kind"] == "matches"
    assert len(result["results"]) == 4  # every doc in this small corpus
    assert result["results"][0]["doc_id"] == "cats_lots"
    assert result["results"][0]["total_matches"] > 0
    # everything after the real match is a fallback fill, not another match
    for r in result["results"][1:]:
        assert r["total_matches"] == 0


def test_browse_fallback_fill_entries_have_a_real_score(browse_index):
    result = browse_index.browse("cats")
    for r in result["results"][1:]:
        assert isinstance(r["score"], float)
        assert r["score"] >= 0.0


def test_browse_sorts_by_total_matches_first(browse_index):
    idx = InvertedIndex()
    idx.add_document("mentions_once", "cats and dogs living together")
    idx.add_document("mentions_lots", "cats cats cats cats")
    result = idx.browse("cats")
    assert result["results"][0]["doc_id"] == "mentions_lots"
    assert result["results"][0]["total_matches"] == 4


def test_browse_matching_doc_has_no_closest_word(browse_index):
    result = browse_index.browse("cats")
    matching = result["results"][0]
    assert matching["closest_word"] is None
    assert matching["closest_distance"] is None


def test_browse_highlight_terms_uses_matched_terms_when_present(browse_index):
    result = browse_index.browse("cats")
    assert result["results"][0]["highlight_terms"] == ["cats"]


def test_browse_includes_full_document_text(browse_index):
    result = browse_index.browse("cats")
    assert result["results"][0]["text"] == "cats cats cats are wonderful independent animals"


# ---------- browse: closest-fallback (zero matches anywhere) ----------

@pytest.fixture
def no_match_index():
    idx = InvertedIndex()
    # "cart" is distance 2 from "cats" - outside the typo-tolerance
    # threshold (1, for a 4-letter word), so it correctly does NOT
    # register as a real match, but it's still the nearest word in the
    # corpus once we're already in "nothing matched" territory.
    idx.add_document("near_miss", "a rusty cart wandered by the house")
    idx.add_document("far_1", "dogs are loyal and love to play fetch")
    idx.add_document("far_2", "the weather today is sunny and warm")
    return idx


def test_browse_falls_back_when_nothing_matches(no_match_index):
    result = no_match_index.browse("cats")
    assert result["result_kind"] == "closest_fallback"
    assert len(result["results"]) == 3  # shows every doc, not just the nearest one
    assert result["total"] == 3


def test_browse_fallback_sorts_nearest_word_first(no_match_index):
    result = no_match_index.browse("cats")
    assert result["results"][0]["doc_id"] == "near_miss"
    assert result["results"][0]["closest_word"] == "cart"
    assert result["results"][0]["closest_distance"] == 2


def test_browse_fallback_has_no_distance_threshold(no_match_index):
    # Unlike typo-tolerant search, fallback mode doesn't cut off at a
    # distance threshold - if it did, every result here would be None,
    # since reaching this mode already means nothing cleared that bar.
    result = no_match_index.browse("cats")
    for r in result["results"]:
        assert r["closest_word"] is not None
        assert r["closest_distance"] is not None
        assert r["total_matches"] == 0


def test_browse_fallback_orders_by_ascending_distance(no_match_index):
    result = no_match_index.browse("cats")
    distances = [r["closest_distance"] for r in result["results"]]
    assert distances == sorted(distances)


def test_browse_fallback_score_derived_from_distance(no_match_index):
    # score = 1/(1+distance): distance 2 -> score 1/3, distance 3 -> score 1/4.
    result = no_match_index.browse("cats")
    for r in result["results"]:
        expected = round(1 / (1 + r["closest_distance"]), 4)
        assert r["score"] == expected
    # and a nearer word always scores strictly higher than a farther one
    scores = [r["score"] for r in result["results"]]
    assert scores == sorted(scores, reverse=True)


def test_browse_fallback_highlight_terms_uses_closest_word(no_match_index):
    result = no_match_index.browse("cats")
    near_miss = result["results"][0]
    assert near_miss["highlight_terms"] == ["cart"]


def test_browse_fallback_empty_document_has_no_closest_word():
    idx = InvertedIndex()
    idx.add_document("real_content", "completely unrelated topic here")
    idx.add_document("only_stopwords", "the a an is")  # nothing indexable at all
    result = idx.browse("cats")
    empty_doc = next(r for r in result["results"] if r["doc_id"] == "only_stopwords")
    assert empty_doc["closest_word"] is None
    assert empty_doc["closest_distance"] is None
    assert empty_doc["score"] == 0.0


def test_browse_no_documents_at_all_returns_empty_not_fallback():
    idx = InvertedIndex()
    result = idx.browse("cats")
    assert result["results"] == []
    assert result["total"] == 0


def test_browse_returns_fewer_than_limit_when_corpus_is_smaller():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are great")
    idx.add_document("d2", "dogs are great")
    result = idx.browse("cats", limit=5)  # only 2 docs exist total
    assert len(result["results"]) == 2
    assert result["total"] == 2


def test_browse_pagination_crosses_the_matches_to_fallback_boundary():
    # 2 real matches + 3 fallback-fill docs = 5 total. Paging with
    # limit=2 should walk cleanly across the matches/fallback split
    # inside browse()'s single concatenated list, not just within one
    # side of it (the other pagination tests only ever cover an
    # all-real-matches corpus).
    idx = InvertedIndex()
    idx.add_document("match_1", "cats cats cats")
    idx.add_document("match_2", "cats and other things")
    idx.add_document("fallback_1", "dogs are loyal and love to play fetch")
    idx.add_document("fallback_2", "the weather today is sunny and warm")
    idx.add_document("fallback_3", "completely unrelated topic entirely")

    page1 = idx.browse("cats", limit=2, offset=0)
    page2 = idx.browse("cats", limit=2, offset=2)
    page3 = idx.browse("cats", limit=2, offset=4)

    assert [r["doc_id"] for r in page1["results"]] == ["match_1", "match_2"]
    assert all(r["total_matches"] > 0 for r in page1["results"])

    assert len(page2["results"]) == 2
    assert all(r["total_matches"] == 0 for r in page2["results"])

    assert len(page3["results"]) == 1
    assert page3["results"][0]["total_matches"] == 0

    # every page agrees on the same total and result_kind
    for page in (page1, page2, page3):
        assert page["total"] == 5
        assert page["result_kind"] == "matches"


# ---------- browse: declining a typo correction ----------

def test_browse_typo_correction_applies_by_default():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are wonderful")
    idx.add_document("d2", "rodents live in sewers")
    result = idx.browse("rats")  # "rats" isn't in the corpus at all
    assert result["corrected_terms"] == {"rats": ["cats"]}
    assert result["results"][0]["doc_id"] == "d1"
    assert result["results"][0]["total_matches"] > 0


def test_browse_allow_typo_correction_false_disables_fuzzy_fallback():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are wonderful")
    idx.add_document("d2", "rodents live in sewers")
    result = idx.browse("rats", allow_typo_correction=False)
    assert result["corrected_terms"] == {}
    # nothing literally contains "rats", so this should be a pure
    # closest-word fallback on the literal term, not a "cats" match
    assert result["result_kind"] == "closest_fallback"
    assert all(r["total_matches"] == 0 for r in result["results"])


def test_browse_allow_typo_correction_false_does_not_affect_real_matches():
    # "rats" genuinely exists in this corpus, so disabling correction
    # should have zero effect - the exact match still wins.
    idx = InvertedIndex()
    idx.add_document("d1", "cats are wonderful")
    idx.add_document("d2", "rats live in sewers")
    result = idx.browse("rats", allow_typo_correction=False)
    assert result["corrected_terms"] == {}
    assert result["results"][0]["doc_id"] == "d2"
    assert result["results"][0]["total_matches"] > 0


def test_browse_allow_typo_correction_false_works_inside_boolean_query():
    idx = InvertedIndex()
    idx.add_document("d1", "cats and something else entirely")
    idx.add_document("d2", "dogs are loyal companions")
    result = idx.browse("rats AND dogs", allow_typo_correction=False)
    assert result["corrected_terms"] == {}
    # "rats" resolves to nothing without correction, so d1 (which only
    # has "cats", the word "rats" would have been corrected to) must
    # NOT register as a match on "rats" - it has zero matches, since it
    # doesn't contain "dogs" either.
    d1 = next(r for r in result["results"] if r["doc_id"] == "d1")
    assert d1["total_matches"] == 0
    # "dogs" is a real, independently-resolved term and legitimately
    # matches d2 on its own - that's expected, not related to correction.
    d2 = next(r for r in result["results"] if r["doc_id"] == "d2")
    assert d2["total_matches"] > 0
    assert "dogs" in d2["term_counts"]


# ---------- browse: pagination ----------

@pytest.fixture
def many_docs_index():
    idx = InvertedIndex()
    for i in range(12):
        idx.add_document(f"d{i}", f"cats appear {i} times in this document")
    return idx


def test_browse_limit_returns_only_that_many(many_docs_index):
    result = many_docs_index.browse("cats", limit=5)
    assert len(result["results"]) == 5
    assert result["total"] == 12


def test_browse_offset_skips_earlier_results(many_docs_index):
    first_page = many_docs_index.browse("cats", limit=5, offset=0)
    second_page = many_docs_index.browse("cats", limit=5, offset=5)
    first_ids = {r["doc_id"] for r in first_page["results"]}
    second_ids = {r["doc_id"] for r in second_page["results"]}
    assert first_ids.isdisjoint(second_ids)


def test_browse_total_reflects_full_count_regardless_of_limit(many_docs_index):
    result = many_docs_index.browse("cats", limit=3)
    assert result["total"] == 12
    assert len(result["results"]) == 3


def test_browse_no_limit_returns_everything(many_docs_index):
    result = many_docs_index.browse("cats", limit=None)
    assert len(result["results"]) == 12


def test_browse_default_limit_is_five(many_docs_index):
    result = many_docs_index.browse("cats")
    assert len(result["results"]) == 5


def test_exact_match_is_never_overridden_by_fuzzy():
    # "cats" exists exactly - fuzzy fallback must not kick in and pull
    # in unrelated near-matches.
    idx = InvertedIndex()
    idx.add_document("d1", "cats are great")
    idx.add_document("d2", "cars are fast")  # 1 edit away from "cats"
    detailed = idx.search_detailed("cats")
    assert detailed["corrected_terms"] == {}
    assert {r["doc_id"] for r in detailed["results"]} == {"d1"}


# ---------- thread safety ----------

def test_concurrent_add_document_no_lost_writes():
    idx = InvertedIndex()
    n_threads = 20
    docs_per_thread = 5
    errors = []

    def worker(thread_id):
        try:
            for i in range(docs_per_thread):
                idx.add_document(f"t{thread_id}_d{i}", f"unique content {thread_id} {i}")
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert idx.stats()["documents"] == n_threads * docs_per_thread


def test_concurrent_search_while_writing_does_not_raise():
    idx = InvertedIndex()
    idx.add_document("seed", "initial seed document about cats")
    errors = []

    def writer():
        for i in range(50):
            try:
                idx.add_document(f"w{i}", f"document number {i} about dogs")
            except Exception as e:  # pragma: no cover
                errors.append(e)

    def reader():
        for _ in range(50):
            try:
                idx.search("cats dogs")
            except Exception as e:  # pragma: no cover
                errors.append(e)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []