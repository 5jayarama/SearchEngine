# Full-Text Search Engine
A search engine built from scratch. No libraries or dependancies.

**HOSTED LIVE: https://adarshjayaram.pythonanywhere.com/**

## How to run this program locally

Requires Python 3.10+.

1. `git clone https://github.com/5jayarama/SearchEngine.git`
2. `cd SearchEngine`
3. `pip install -r requirements.txt` (use `pip3` if `pip` isn't found)
4. `python app.py` (use `python3` if `python` isn't found)
5. Open http://localhost:5000/ in any browser. It will load with 10 sample documents already indexed.

## How the results ranking works

The program ranks by number of matches, then by distance after all documents with matched terms are exhausted. Score is the tiebreaker if the number of matched terms or the distance is equal between documents.

**How score works:** This program uses a BM25 relevance score. In short, it first checks how often the search terms appear, and then divides it by the length of the document. It's a simple search algorithm to prioritize documents that center around the searched term, or in other words to search for the most *relevant* document. When nothing matches exactly, score instead comes from the nearest similar word found in that document.

**How distance works:** Distance, again, is very simple: it is the number of characters differing from the searched term. For instance, catz has a distance of 1, because one character is different. But so does rats, which is much less likely to be a typo. Anything with a distance above 1 usually means the words aren't really alike, it's just the closest term available.

**How autocorrect works:** If there are no exact matches in the documents, the system will autocorrect by up to one distance to the closest matching term.

## How the program works

- `search_engine.py:` the actual search engine.
- `file_extract.py:` pulls plain text out of uploaded `.docx`/`.pdf`
  files (`python-docx`, `pypdf`) so they can be indexed the same way as
  pasted text. Scanned PDFs (image-only, no real text layer) are
  rejected with a clear error rather than silently indexing nothing.
- `app.py:` Flask routes: add a document (text or file upload), delete
  one, search, browse, get stats
- `static/index.html:` minimal UI to search, add documents, and upload
  files live. Recent searches (last 5) are remembered in the browser's
  `localStorage` and shown as suggestions in the search box

## Query syntax

| Query | Meaning |
|---|---|
| `cats sleeping` | Ranked search - any matching term, sorted by relevance |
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

## Limitations (known, not accidental)

- **No operator precedence.** `cats AND dogs OR birds` evaluates strictly
  left to right (`(cats AND dogs) OR birds`), not with OR/AND precedence
  like a programming language. A real query planner would build an
  actual expression tree; this doesn't, to keep the parser simple.
- **Fuzzy matching is a linear scan** over the vocabulary (`_fuzzy_matches`).
  Fine at hundreds or thousands of terms.
- **No persistence.** Everything lives in memory and resets on restart
- **One lock for the whole index.** Simple and correct, but every write
  blocks every read. A production system would use finer-grained locking
  or push this to a database that already handles concurrency.
- **`/api/browse` returning every document doesn't scale to a real
  corpus.** It's fine for tens or hundreds of documents (the UI use
  case here); at web scale you'd never return the full corpus for every
  query. This is a demo/browsing convenience, not how production search
  results pages work.
- **Scanned PDFs are not supported** A scanned PDF is
  really just an image of a page — there's no text embedded in the
  file for `pypdf` (or anything short of OCR) to pull out. Uploading
  one returns a clear 422 error rather than silently indexing an empty
  document. Supporting these would mean adding OCR (e.g. Tesseract),
  which is too heavy and slow for this project. If needed, the user can 
  use any modern day pdf text extractor.

## Tests
```
pytest -v
```
114 tests across four files at time of writing:

- `test_search_engine.py`
- `test_advanced_search.py`
- `test_file_extract.py`
- `test_app.py`