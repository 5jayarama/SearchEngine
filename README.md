# Full-Text Search Engine
A search engine built from scratch. No libraries or dependancies.



<strong>Explanation</strong><br>
The program ranks by number of matches, then by distance after all documents with 
matched terms are exhausted. Score is the tiebreaker if the number of matched terms or 
the distance is equal between documents. <br>
<strong>How score works:</strong> This program uses a BM25 relevance score. In short, it
first checks how often the search terms appear, and then divides it by the length of the 
document. Its a simple search algorithm to prioritize documents that center around the 
searched term, or in other words to search for the most <em>relevant</em> document. When 
nothing matches exactly, score instead comes from the nearest similar word found in that 
document. <br>
<strong>How distance works:</strong> Distance, again, is very simple: it is the number 
of characters differing from the searched term. For instance, catz has a distance of 1, 
because one character is different. But so does rats, which is much less likely to be a 
typo. Anything with a distance above 1 usually means the words aren't really alike, it's 
just the closest term available. <br>
<strong>How autocorrect works:</strong> If there are no exact matches in the documents, 
the system will autocorrect by up to one distance to the closest matching term. 

## How to run this program locally:

1. git clone <http link>
2. pip install -r requirements.txt
3. python app.py
4. Open http://localhost:5000/ on any browser. It will load with 10 sample documents.

## How the results ranking works

The program ranks by number of matches, then by distance after all documents with matched terms are exhausted. Score is the tiebreaker if the number of matched terms or the distance is equal between documents.

**How score works:** This program uses a BM25 relevance score. In short, it first checks how often the search terms appear, and then divides it by the length of the document. It's a simple search algorithm to prioritize documents that center around the searched term, or in other words to search for the most *relevant* document. When nothing matches exactly, score instead comes from the nearest similar word found in that document.

**How distance works:** Distance, again, is very simple: it is the number of characters differing from the searched term. For instance, catz has a distance of 1, because one character is different. But so does rats, which is much less likely to be a typo. Anything with a distance above 1 usually means the words aren't really alike, it's just the closest term available.

**How autocorrect works:** If there are no exact matches in the documents, the system will autocorrect by up to one distance to the closest matching term.

## How the program works

- `search_engine.py` — the actual engine. No external search libs.
  - `tokenize()` — lowercases, strips punctuation, drops stop words
  - `InvertedIndex` — dict of `term -> set(doc_ids)`, so a query only ever
    touches documents that share a term, never the whole corpus
  - `_bm25_score()` — the same ranking family used by Elasticsearch/Lucene:
    weighs term frequency (saturating, so "the the the" doesn't dominate)
    against inverse document frequency (rare terms count more) and
    normalizes for document length
  - Positional index (`Document.raw_tokens` / `.positions`) — powers
    phrase search by keeping word order, including stop words, so
    `"state of the art"` matches literally rather than as loose keywords
  - Query parser — plain queries (`cats sleeping`) rank by relevance
    across any matching term. Adding `AND` / `OR` / `NOT`, a `-exclude`
    prefix, or a `"quoted phrase"` switches into boolean filtering mode,
    evaluated left to right with no operator precedence (documented, not
    hidden — see Limitations below)
  - Typo tolerance (`_fuzzy_matches`, `_levenshtein`) — if a term has
    zero exact matches, falls back to the closest vocabulary term(s) by
    edit distance (threshold scales with word length)
  - Thread safety — a single `threading.RLock` wraps every read and
    write, so concurrent Flask requests can't corrupt the index
- `file_extract.py` — pulls plain text out of uploaded `.docx`/`.pdf`
  files (`python-docx`, `pypdf`) so they can be indexed the same way as
  pasted text. Scanned PDFs (image-only, no real text layer) are
  rejected with a clear error rather than silently indexing nothing —
  see Limitations.
- `app.py` — Flask routes: add a document (text or file upload), delete
  one, search, browse, get stats
- `static/index.html` — minimal UI to search, add documents, and upload
  files live. Recent searches (last 5) are remembered in the browser's
  `localStorage` and shown as suggestions when the search box is
  focused, narrowing as you type — a small client-side feature, not
  part of the search engine itself.

## Query syntax

| Query | Meaning |
|---|---|
| `cats sleeping` | Ranked search — any matching term, sorted by relevance |
| `cats AND dogs` | Both terms must be present |
| `cats OR fish` | Either term |
| `cats NOT dogs` / `cats -dogs` | Excludes documents containing "dogs" |
| `"machine learning"` | Exact phrase, word order and stop words included |
| `catz` (typo) | Falls back to the closest detected term ("cats") automatically |

## API

```
POST /api/documents           {"text": "...", "doc_id": "optional"}
POST /api/documents/upload    multipart/form-data: file=<.docx or .pdf>, doc_id=optional
DELETE /api/documents/<id>
GET  /api/search?q=...&limit=10               -> {results, mode, corrected_terms} (filters non-matches out)
GET  /api/browse?q=...&limit=5&offset=0       -> {results, result_kind, total, has_more, corrected_terms}
GET  /api/stats
```

`/api/documents/upload` extracts text from the file and indexes it exactly
like `POST /api/documents` — same doc_id rules, same 409 on a duplicate.
It returns 400 for an unsupported file type (anything but `.docx`/`.pdf`)
and 422 specifically when no text could be extracted (see Limitations —
this is almost always a scanned PDF).

`/api/search` is a strict filter — AND/OR/NOT/phrase queries hide documents
that don't satisfy them, same as a normal search box. `/api/browse` (what
the UI uses) works differently: it always sorts real matches first (by
match count, then BM25 score), but if there aren't enough real matches to
fill the requested `limit`, it pads the rest of the page with the
remaining documents ranked by how close each one's nearest word is to the
query — every result carries a numeric `score` either way, so nothing on
the page is left unranked or unscored. `total` is the full document
count (since paging can eventually walk the whole corpus), and `has_more`
tells the caller when there's nothing further to load.

`result_kind` is a page-level hint, not a per-row one: `"matches"` means
at least one real match exists somewhere in the corpus (even if this
particular page also includes fallback-ranked rows to fill it out);
`"closest_fallback"` means nothing in the entire corpus matched at all,
so every row on every page is a best-effort ranking. Check each result's
own `total_matches` to know whether that specific row is a real match or
a fallback fill.

Unlike typo-tolerant search, the fallback ranking has no distance
threshold — it always attempts a nearest-word score (`1/(1+distance)`,
so closer is higher), even if the nearest word is quite far, because the
alternative is an unranked, unscored row. `closest_word`/`closest_distance`
are `None` (and `score` is `0.0`) only for a document with no indexable
words at all — e.g. one that's entirely stop words.

`limit`/`offset` paginate: `limit` defaults to 5, accepts any positive
integer, or `all` for no cap. The UI uses this for infinite scroll — when
"All" is selected, it fetches in batches of 20 as the page scrolls, rather
than requesting the whole corpus at once. Performance note: whenever the
page includes any fallback-ranked rows, the nearest-word distance has to
be computed for every non-matching document in the corpus up front, since
sorting depends on it — this can't be deferred to just the visible page
the way a pure-matches sort can (see the `browse()` docstring for why).
A query with plenty of real matches to fill the page never pays this
cost at all.

## Limitations (known, not accidental)

- **No operator precedence.** `cats AND dogs OR birds` evaluates strictly
  left to right (`(cats AND dogs) OR birds`), not with OR/AND precedence
  like a programming language. A real query planner would build an
  actual expression tree; this doesn't, to keep the parser simple.
- **Fuzzy matching is a linear scan** over the vocabulary (`_fuzzy_matches`).
  Fine at hundreds or thousands of terms; a real system would use a
  BK-tree or trigram index so it doesn't degrade as vocabulary grows.
- **No persistence.** Everything lives in memory and resets on restart —
  intentionally out of scope for this pass. Swapping `InvertedIndex`'s
  internal dicts for SQLite (or pickling to disk) would fix this without
  changing the public API.
- **One lock for the whole index.** Simple and correct, but every write
  blocks every read. A production system would use finer-grained locking
  or push this to a database that already handles concurrency.
- **`/api/browse` returning every document doesn't scale to a real
  corpus.** It's fine for tens or hundreds of documents (the UI use
  case here); at web scale you'd never return the full corpus for every
  query — this is a demo/browsing convenience, not how production search
  results pages work.
- **Scanned PDFs are not supported** A scanned PDF is
  really just an image of a page — there's no text embedded in the
  file for `pypdf` (or anything short of OCR) to pull out. Uploading
  one returns a clear 422 error rather than silently indexing an empty
  document. Supporting these would mean adding OCR (e.g. Tesseract),
  which is a heavier, slower, and less accurate addition than
  extracting text that's already there.

## Tests

```
pytest -v
```

114 tests across four files:

- `test_search_engine.py` — tokenizer edge cases (punctuation, stop words,
  numbers, underscores), index mutation (add/remove, duplicate IDs, avg
  length recompute), and ranking behavior (relevance ordering, limit,
  IDF sanity checks, empty-query/no-match handling)
- `test_advanced_search.py` — boolean operators (AND/OR/NOT, `-exclude`,
  case-insensitivity), phrase search (adjacency, stop words, combined
  with AND), typo tolerance (edit-distance fallback, correction
  reporting, exact matches never overridden), thread safety (concurrent
  writes with no lost documents, concurrent read+write with no
  exceptions), and browse mode (matches always ranked first, fallback
  fill entries with a real distance-derived score when a page isn't
  full of real matches, no-threshold nearest-word ranking when nothing
  matches at all, pagination with offset/limit)
- `test_file_extract.py` — DOCX/PDF extraction using real generated
  files (via `python-docx`/`reportlab`, not mocks): reading real text,
  skipping empty paragraphs, dispatch by extension (case-insensitive),
  rejecting unsupported extensions, and the scanned-PDF path (a blank
  PDF page correctly raises `NoExtractableText`)
- `test_app.py` — every API route including error paths (missing text,
  duplicate ID, missing query param), the query modes and correction
  reporting, and file upload (DOCX, real-text PDF, scanned-PDF 422,
  unsupported type 400, duplicate ID 409), using Flask's test client