import math
import pytest

from search_engine import tokenize, InvertedIndex, Document


# ---------- tokenize ----------

def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Cats, Dogs! And-Birds.") == ["cats", "dogs", "birds"]


def test_tokenize_removes_stop_words():
    assert tokenize("the cat is on the mat") == ["cat", "mat"]


def test_tokenize_empty_string():
    assert tokenize("") == []


def test_tokenize_only_stop_words():
    assert tokenize("the a an is") == []


def test_tokenize_handles_numbers():
    assert tokenize("BM25 scores top10 results") == ["bm25", "scores", "top10", "results"]


# ---------- Document ----------

def test_document_term_frequencies():
    doc = Document("d1", "cat cat dog")
    assert doc.term_freqs["cat"] == 2
    assert doc.term_freqs["dog"] == 1
    assert doc.length == 3


# ---------- InvertedIndex: add / remove ----------

def test_add_document_appears_in_index():
    idx = InvertedIndex()
    idx.add_document("d1", "cats are independent animals")
    assert "d1" in idx.index["cats"]
    assert idx.stats()["documents"] == 1


def test_add_duplicate_doc_id_raises():
    idx = InvertedIndex()
    idx.add_document("d1", "cats")
    with pytest.raises(ValueError):
        idx.add_document("d1", "dogs")


def test_remove_document_clears_postings():
    idx = InvertedIndex()
    idx.add_document("d1", "unique_term_xyz")
    idx.remove_document("d1")
    assert "unique_term_xyz" not in idx.index
    assert idx.stats()["documents"] == 0


def test_remove_nonexistent_document_is_a_noop():
    idx = InvertedIndex()
    idx.add_document("d1", "cats")
    idx.remove_document("does_not_exist")  # should not raise
    assert idx.stats()["documents"] == 1


def test_remove_one_of_two_docs_keeps_shared_term():
    idx = InvertedIndex()
    idx.add_document("d1", "cats and dogs")
    idx.add_document("d2", "cats only")
    idx.remove_document("d1")
    assert "d2" in idx.index["cats"]
    assert "d1" not in idx.index.get("cats", set())


def test_avg_doc_length_recomputes_after_remove():
    # "a" is a stop word and gets dropped by tokenize(), so word counts
    # below are post-stop-word-removal, not raw word counts.
    idx = InvertedIndex()
    idx.add_document("short", "cat dog bird")               # 3 tokens
    idx.add_document("long", "cat dog bird fox owl hawk crow")  # 7 tokens
    assert idx._avg_doc_length == pytest.approx(5.0)
    idx.remove_document("long")
    assert idx._avg_doc_length == pytest.approx(3.0)


# ---------- search / ranking ----------

@pytest.fixture
def sample_index():
    idx = InvertedIndex()
    idx.add_document("cats", "Cats are independent animals that sleep most of the day.")
    idx.add_document("dogs", "Dogs are loyal companions bred for herding and guarding.")
    idx.add_document("mixed", "Unlike cats, most dogs need daily attention from humans.")
    return idx


def test_search_returns_only_matching_docs(sample_index):
    results = sample_index.search("herding")
    doc_ids = {r["doc_id"] for r in results}
    assert doc_ids == {"dogs"}


def test_search_no_matches_returns_empty_list(sample_index):
    assert sample_index.search("blockchain") == []


def test_search_empty_query_returns_empty_list(sample_index):
    assert sample_index.search("") == []


def test_search_only_stop_words_returns_empty_list(sample_index):
    assert sample_index.search("the and a") == []


def test_search_ranks_more_relevant_doc_higher(sample_index):
    # "cats" appears prominently in the cats doc and only in passing
    # in the mixed doc — cats doc should outrank mixed doc.
    results = sample_index.search("cats sleep")
    ids_in_order = [r["doc_id"] for r in results]
    assert ids_in_order[0] == "cats"


def test_search_respects_limit(sample_index):
    idx = InvertedIndex()
    for i in range(5):
        idx.add_document(f"d{i}", "shared_term appears in every doc here")
    results = idx.search("shared_term", limit=2)
    assert len(results) == 2


def test_search_scores_are_positive_and_descending(sample_index):
    results = sample_index.search("cats dogs")
    scores = [r["score"] for r in results]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_term_unique_to_corpus_has_nonzero_idf():
    idx = InvertedIndex()
    idx.add_document("d1", "narwhal appears once")
    idx.add_document("d2", "completely different content here")
    assert idx._idf("narwhal") > 0


def test_tokenizer_splits_on_underscores():
    # The tokenizer regex is [a-z0-9]+, so underscores act as a
    # separator rather than being part of the token.
    assert tokenize("rare_unique_word") == ["rare", "unique", "word"]


def test_term_in_every_document_has_low_but_nonnegative_idf():
    idx = InvertedIndex()
    idx.add_document("d1", "shared word one")
    idx.add_document("d2", "shared word two")
    idx.add_document("d3", "shared word three")
    idf = idx._idf("shared")
    assert idf >= 0
    assert not math.isnan(idf)


def test_snippet_contains_query_term_context(sample_index):
    results = sample_index.search("herding")
    assert "herding" in results[0]["snippet"].lower()


def test_search_on_empty_index_returns_empty_list():
    idx = InvertedIndex()
    assert idx.search("anything") == []
