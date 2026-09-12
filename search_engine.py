"""
From-scratch full-text search engine.

Core pieces:
  - Tokenizer: lowercases, strips punctuation, removes stop words
  - Inverted index: term -> {doc_id: term_frequency}
  - Positional index: per-document term -> [positions], used for phrase search
  - BM25 ranking: same scoring family used by Elasticsearch/Lucene
  - Query language: plain queries rank by relevance (OR semantics);
    AND / OR / NOT / "phrase" switch into boolean filtering mode
  - Typo tolerance: falls back to edit-distance matching when a term
    has no exact match in the vocabulary
  - Thread-safety: a single lock guards all reads and writes, so
    concurrent requests can't corrupt the index

No external search libraries.
"""

import re
import math
import threading
from collections import defaultdict, Counter

# words not included in the search
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "it", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "them", "his", "her", "its", "our", "their",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Splits a query into: quoted phrases, negated words/phrases (-word, -"a b"),
# operator keywords (AND/OR/NOT — checked case-insensitively later), or
# plain words. Order matters: longer/more specific patterns must come first.
QUERY_TOKEN_RE = re.compile(r'-"[^"]+"|"[^"]+"|-[A-Za-z0-9]+|[A-Za-z0-9]+')

BOOLEAN_KEYWORDS = {"AND", "OR", "NOT"}


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stop words."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOP_WORDS]


def _levenshtein(a: str, b: str) -> int:
    """Classic edit-distance DP. Used for typo-tolerant fallback matching."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


class Document:
    __slots__ = ("doc_id", "text", "raw_tokens", "term_freqs", "positions", "length")

    def __init__(self, doc_id: str, text: str):
        self.doc_id = doc_id
        self.text = text
        # raw_tokens keeps stop words in place so phrase adjacency (e.g.
        # "state of the art") can be checked against the original word
        # order. term_freqs/length exclude stop words, since those are
        # what drive relevance scoring and the inverted index.
        self.raw_tokens = TOKEN_RE.findall(text.lower())
        self.term_freqs = Counter(t for t in self.raw_tokens if t not in STOP_WORDS)
        self.length = sum(self.term_freqs.values())
        self.positions: dict[str, list[int]] = defaultdict(list)
        for i, tok in enumerate(self.raw_tokens):
            self.positions[tok].append(i)


class InvertedIndex:
    """
    Maps term -> set of doc_ids that contain it.
    Ranking is computed at query time from stored per-document term
    frequencies plus corpus-wide document frequencies (BM25).

    All public methods acquire a single RLock, so concurrent reads and
    writes from multiple threads (e.g. Flask handling requests in
    parallel) can't interleave and corrupt internal state. This trades
    write throughput for correctness, which is the right trade for a
    demo-scale index — a production system would use finer-grained
    locking or a database that handles this natively.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1          # term frequency saturation
        self.b = b            # length normalization strength
        self.index: dict[str, set[str]] = defaultdict(set)
        self.documents: dict[str, Document] = {}
        self._avg_doc_length = 0.0
        self._lock = threading.RLock()

    # ---------- mutation ----------

    def add_document(self, doc_id: str, text: str) -> None:
        with self._lock:
            if doc_id in self.documents:
                raise ValueError(f"doc_id '{doc_id}' already indexed")
            doc = Document(doc_id, text)
            self.documents[doc_id] = doc
            for term in doc.term_freqs:
                self.index[term].add(doc_id)
            self._recompute_avg_length()

    def remove_document(self, doc_id: str) -> None:
        with self._lock:
            doc = self.documents.pop(doc_id, None)
            if doc is None:
                return
            for term in doc.term_freqs:
                self.index[term].discard(doc_id)
                if not self.index[term]:
                    del self.index[term]
            self._recompute_avg_length()

    def _recompute_avg_length(self) -> None:
        if not self.documents:
            self._avg_doc_length = 0.0
            return
        total = sum(d.length for d in self.documents.values())
        self._avg_doc_length = total / len(self.documents)

    # ---------- scoring ----------

    def _idf(self, term: str) -> float:
        n = len(self.documents)
        df = len(self.index.get(term, ()))
        if df == 0:
            return 0.0
        return max(math.log((n - df + 0.5) / (df + 0.5) + 1), 1e-9)

    def _bm25_score(self, doc: Document, query_terms: list[str]) -> float:
        score = 0.0
        for term in query_terms:
            tf = doc.term_freqs.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf(term)
            denom = tf + self.k1 * (
                1 - self.b + self.b * (doc.length / self._avg_doc_length)
            )
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    # ---------- typo tolerance ----------

    def _fuzzy_matches(self, term: str, max_results: int = 3) -> list[str]:
        """
        Find vocabulary terms close to `term` by edit distance, for when
        `term` itself has no postings. Threshold scales with word length
        (short words tolerate less distortion before becoming a different
        word). This is a simple O(vocabulary) scan — fine at demo scale;
        a production system would use a BK-tree or trigram index instead.
        """
        threshold = 1 if len(term) <= 4 else 2
        best: list[str] = []
        best_dist = threshold + 1
        for vocab_term in self.index:
            if not self.index[vocab_term]:
                continue
            d = _levenshtein(term, vocab_term)
            if d > threshold:
                continue
            if d < best_dist:
                best = [vocab_term]
                best_dist = d
            elif d == best_dist:
                best.append(vocab_term)
        return best[:max_results]

    def _resolve_term(self, term: str, allow_fuzzy: bool = True) -> tuple[list[str], set[str]]:
        """
        Look up `term` exactly; if it has no postings and `allow_fuzzy`
        is True, fall back to the closest vocabulary term(s) by edit
        distance. Returns the actual matched vocabulary term(s) (for
        scoring) and the union of their doc ids. With allow_fuzzy=False,
        a term with no exact postings simply resolves to nothing - used
        when the person has explicitly said "no, search for what I
        actually typed" after a typo-tolerant correction.
        """
        if term in self.index and self.index[term]:
            return [term], set(self.index[term])
        if not allow_fuzzy:
            return [], set()
        matches = self._fuzzy_matches(term)
        if not matches:
            return [], set()
        doc_ids: set[str] = set()
        for m in matches:
            doc_ids |= self.index[m]
        return matches, doc_ids

    # ---------- phrase search ----------

    def _phrase_doc_ids(self, phrase_text: str) -> set[str]:
        """
        Docs where the phrase's words appear contiguously, in order,
        exactly as in the original text (stop words included, so
        "state of the art" is matched literally rather than as loose
        keywords). Narrows candidates via the inverted index on any
        non-stop-word in the phrase before scanning token positions.
        """
        phrase_tokens = TOKEN_RE.findall(phrase_text.lower())
        if not phrase_tokens:
            return set()
        if len(phrase_tokens) == 1:
            return set(self.index.get(phrase_tokens[0], set()))

        content_terms = [t for t in phrase_tokens if t not in STOP_WORDS]
        for t in content_terms:
            if t not in self.index or not self.index[t]:
                return set()  # a required word appears nowhere at all

        candidates = (
            set.intersection(*(self.index[t] for t in content_terms))
            if content_terms
            else set(self.documents.keys())
        )

        n = len(phrase_tokens)
        matches = set()
        for doc_id in candidates:
            rt = self.documents[doc_id].raw_tokens
            for i in range(len(rt) - n + 1):
                if rt[i:i + n] == phrase_tokens:
                    matches.add(doc_id)
                    break
        return matches

    # ---------- query parsing (boolean mode) ----------

    @staticmethod
    def _classify_query_token(tok: str) -> dict:
        if tok.upper() in BOOLEAN_KEYWORDS:
            return {"kind": "operator", "value": tok.upper()}
        if tok.startswith('-"') and tok.endswith('"'):
            return {"kind": "phrase", "value": tok[2:-1], "negate": True}
        if tok.startswith('"') and tok.endswith('"'):
            return {"kind": "phrase", "value": tok[1:-1], "negate": False}
        if tok.startswith('-') and len(tok) > 1:
            return {"kind": "term", "value": tok[1:].lower(), "negate": True}
        return {"kind": "term", "value": tok.lower(), "negate": False}

    def _is_boolean_query(self, raw_tokens: list[str]) -> bool:
        for tok in raw_tokens:
            c = self._classify_query_token(tok)
            if c["kind"] == "operator" or c["kind"] == "phrase" or c.get("negate"):
                return True
        return False

    def _boolean_search(self, raw_tokens: list[str], allow_fuzzy: bool = True):
        """
        Evaluate AND/OR/NOT/phrase clauses left to right (no operator
        precedence — each clause combines with the running result using
        the operator that preceded it; default is AND when none is
        given). Returns (matching doc ids, terms to score by, corrections).
        """
        all_ids = set(self.documents.keys())
        result_set = None
        score_terms: list[str] = []
        corrections: dict[str, list[str]] = {}
        pending_op = "AND"

        for tok in raw_tokens:
            c = self._classify_query_token(tok)
            if c["kind"] == "operator":
                pending_op = c["value"]
                continue

            if c["kind"] == "phrase":
                doc_ids = self._phrase_doc_ids(c["value"])
                matched_terms = tokenize(c["value"])
            else:
                matched_terms, doc_ids = self._resolve_term(c["value"], allow_fuzzy=allow_fuzzy)
                if matched_terms and matched_terms != [c["value"]]:
                    corrections[c["value"]] = matched_terms

            # A clause is excluded if it was written with a '-' prefix,
            # OR if the preceding operator was the NOT keyword.
            effective_negate = c["negate"] or pending_op == "NOT"

            if effective_negate:
                result_set = all_ids - doc_ids if result_set is None else result_set - doc_ids
            else:
                score_terms.extend(matched_terms)
                if result_set is None:
                    result_set = doc_ids
                elif pending_op == "OR":
                    result_set = result_set | doc_ids
                else:  # AND (default)
                    result_set = result_set & doc_ids

            pending_op = "AND"  # reset; only an explicit operator token changes it

        return (result_set or set()), score_terms, corrections

    # ---------- public search ----------

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """Backward-compatible shorthand for search_detailed(...)['results']."""
        return self.search_detailed(query, limit)["results"]

    def search_detailed(self, query: str, limit: int = 10) -> dict:
        """
        Plain queries (no operators, no quotes, no '-' prefix) rank by
        BM25 relevance across any matching term (OR semantics), same as
        a typical search box. Adding AND / OR / NOT / "phrases" switches
        into boolean filtering: the result set is computed by the
        boolean expression, then ranked by BM25 among the terms that
        remain.

        Typo tolerance applies to every plain term (not phrases) in both
        modes: a term with no exact match falls back to the closest
        vocabulary term(s) by edit distance.
        """
        with self._lock:
            raw_tokens = QUERY_TOKEN_RE.findall(query)
            if not raw_tokens:
                return {"results": [], "mode": "ranked", "corrected_terms": {}}

            if self._is_boolean_query(raw_tokens):
                candidate_ids, score_terms, corrections = self._boolean_search(raw_tokens)
                mode = "boolean"
            else:
                terms = tokenize(query)
                if not terms:
                    return {"results": [], "mode": "ranked", "corrected_terms": {}}
                candidate_ids = set()
                score_terms = []
                corrections = {}
                for term in terms:
                    matched, doc_ids = self._resolve_term(term)
                    if matched and matched != [term]:
                        corrections[term] = matched
                    candidate_ids |= doc_ids
                    score_terms.extend(matched)
                mode = "ranked"

            scored = []
            for doc_id in candidate_ids:
                doc = self.documents[doc_id]
                score = self._bm25_score(doc, score_terms) if score_terms else 0.0
                scored.append((score, doc))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            unique_score_terms = list(dict.fromkeys(score_terms))  # dedupe, keep order
            results = []
            for score, doc in scored[:limit]:
                term_counts = {
                    t: doc.term_freqs[t] for t in unique_score_terms if doc.term_freqs.get(t)
                }
                results.append({
                    "doc_id": doc.doc_id,
                    "score": round(score, 4),
                    "term_counts": term_counts,
                    "total_matches": sum(term_counts.values()),
                    "snippet": _make_snippet(doc.text, score_terms),
                })
            return {"results": results, "mode": mode, "corrected_terms": corrections}

    # ---------- browse: matches first, then closeness-ranked fallback fill ----------

    def browse(self, query: str, limit: int | None = 5, offset: int = 0, allow_typo_correction: bool = True) -> dict:
        """
        Always returns up to `limit` documents (fewer only if the corpus
        itself has fewer documents than that) - never stops early just
        because few or no documents actually matched.

        Real matches always come first, sorted by total match count then
        BM25 score. If that's not enough to fill the page, the remaining
        slots are filled with the rest of the corpus, ranked by how
        close each document's nearest word is to the query (by edit
        distance) - no threshold cutoff, since the point here is to
        always attempt a best-effort ranking rather than giving up. A
        document only shows "nothing similar found" (closest_word=None)
        when it has no indexable words at all (e.g. entirely stop
        words) - every other document gets a real word and a real score.

        Every result carries a numeric `score`: the actual BM25 score
        for a real match, or a similarity score derived from edit
        distance (1/(1+distance), so closer is higher) for a fallback
        entry - these two scales are not meant to be compared directly
        against each other, which is why matches are always placed
        ahead of fallback entries structurally, not by sorting the two
        groups together on score alone.

        `result_kind` is a top-level hint for the caller: "matches" if
        at least one real match exists anywhere in the corpus (even if
        this specific page is padded with fallback entries),
        "closest_fallback" if NOTHING in the whole corpus matched at
        all. `total` is the full document count, since paging can
        eventually walk through the entire corpus.

        `allow_typo_correction=False` disables the corpus-wide fuzzy
        fallback used to resolve a term with no exact postings (e.g.
        "rats" silently becoming "cats" because nothing indexed contains
        "rats"). This is for a person who was asked "did you mean X?"
        and said no - the search then runs on exactly what they typed,
        with no vocabulary substitution. It only affects terms that have
        no exact match at all; a term that's already in the vocabulary
        is never touched either way.

        Note on cost: unlike a pure-matches page, computing a fallback
        entry's distance can't be deferred to just the visible page when
        matches alone don't fill it - the fallback portion of the
        ranking is computed for the whole corpus up front so it can be
        sorted before slicing. See also `search()`/`search_detailed()`
        for a strict boolean filter that never pads with non-matches.
        """
        with self._lock:
            raw_tokens = QUERY_TOKEN_RE.findall(query)
            if not raw_tokens:
                return {"results": [], "corrected_terms": {}, "total": 0, "result_kind": "matches"}

            literal_terms = tokenize(query)

            if self._is_boolean_query(raw_tokens):
                _, score_terms, corrections = self._boolean_search(raw_tokens, allow_fuzzy=allow_typo_correction)
            else:
                score_terms = []
                corrections = {}
                for term in literal_terms:
                    matched, _ = self._resolve_term(term, allow_fuzzy=allow_typo_correction)
                    if matched and matched != [term]:
                        corrections[term] = matched
                    score_terms.extend(matched)

            unique_terms = list(dict.fromkeys(score_terms))

            light = []
            for doc_id, doc in self.documents.items():
                term_counts = {
                    t: doc.term_freqs[t] for t in unique_terms if doc.term_freqs.get(t)
                }
                light.append({
                    "doc_id": doc_id,
                    "doc": doc,
                    "score": round(self._bm25_score(doc, unique_terms) if unique_terms else 0.0, 4),
                    "term_counts": term_counts,
                    "total_matches": sum(term_counts.values()),
                })

            matching = [r for r in light if r["total_matches"] > 0]
            non_matching = [r for r in light if r["total_matches"] == 0]
            result_kind = "matches" if matching else "closest_fallback"

            matching.sort(key=lambda r: (r["total_matches"], r["score"]), reverse=True)

            # Best-effort nearest word for every non-matching document -
            # no threshold, since the goal here is "try your best," not
            # "only report if confident." A doc with no indexable words
            # at all is the only case with nothing to report.
            for r in non_matching:
                doc = r["doc"]
                closest_word = closest_distance = None
                if literal_terms and doc.term_freqs:
                    for q in literal_terms:
                        for w in doc.term_freqs:
                            d = _levenshtein(q, w)
                            if closest_distance is None or d < closest_distance:
                                closest_word, closest_distance = w, d
                r["closest_word"] = closest_word
                r["closest_distance"] = closest_distance
                r["fallback_score"] = round(1 / (1 + closest_distance), 4) if closest_distance is not None else 0.0

            non_matching.sort(key=lambda r: (r["closest_distance"] is None, r["closest_distance"] or 0))

            combined = matching + non_matching
            total = len(combined)
            page = combined[offset:offset + limit] if limit is not None else combined[offset:]

            results = []
            for r in page:
                doc = r["doc"]
                is_match = r["total_matches"] > 0
                if is_match:
                    results.append({
                        "doc_id": r["doc_id"],
                        "text": doc.text,
                        "score": r["score"],
                        "term_counts": r["term_counts"],
                        "total_matches": r["total_matches"],
                        "closest_word": None,
                        "closest_distance": None,
                        "snippet": _make_snippet(doc.text, unique_terms),
                        "highlight_terms": list(r["term_counts"].keys()),
                    })
                else:
                    cw = r["closest_word"]
                    results.append({
                        "doc_id": r["doc_id"],
                        "text": doc.text,
                        "score": r["fallback_score"],
                        "term_counts": {},
                        "total_matches": 0,
                        "closest_word": cw,
                        "closest_distance": r["closest_distance"],
                        "snippet": _make_snippet(doc.text, [cw] if cw else []),
                        "highlight_terms": [cw] if cw else [],
                    })

            return {
                "results": results,
                "corrected_terms": corrections,
                "total": total,
                "result_kind": result_kind,
            }

    def stats(self) -> dict:
        with self._lock:
            return {
                "documents": len(self.documents),
                "vocabulary_size": len(self.index),
                "avg_doc_length": round(self._avg_doc_length, 2),
            }


def _make_snippet(text: str, query_terms: list[str], window: int = 12) -> str:
    """
    Make a snippet that covers as many unique query terms as possible. 
    Not just the first match.
    """
    words = text.split()
    lower_words = [w.lower().strip(".,!?;:\"'()") for w in words]
    query_terms_set = set(query_terms)
    hit_indices = [i for i, w in enumerate(lower_words) if w in query_terms_set]

    if not hit_indices:
        return " ".join(words[:window]) + ("..." if len(words) > window else "")

    best_start, best_end, best_coverage = 0, min(window, len(words)), -1
    for i in hit_indices:
        start = max(0, i - window // 2)
        end = min(len(words), start + window)
        coverage = len(query_terms_set & set(lower_words[start:end]))
        if coverage > best_coverage:
            best_start, best_end, best_coverage = start, end, coverage

    snippet = " ".join(words[best_start:best_end])
    prefix = "..." if best_start > 0 else ""
    suffix = "..." if best_end < len(words) else ""
    return f"{prefix}{snippet}{suffix}"