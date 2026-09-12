"""
Flask API around the InvertedIndex.

Each visitor gets their own private search index, not one shared global
index - see get_current_index() below for how that isolation works.

Run:
    pip install -r requirements.txt
    python app.py

Then open http://localhost:5000
"""

import json
import os
import secrets
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_from_directory, session

from search_engine import InvertedIndex
from file_extract import extract_text, UnsupportedFileType, NoExtractableText

app = Flask(__name__, static_folder="static", static_url_path="")
# Needed to sign the session cookie that carries each visitor's anonymous
# id. Random per process start - that's fine, since a restart already
# resets all in-memory data anyway, so there's nothing to keep session
# continuity across restarts for.
app.secret_key = secrets.token_hex(16)

SAMPLE_DATA_PATH = os.path.join(os.path.dirname(__file__), "sample_corpus.json")


def _load_sample_docs() -> list[dict]:
    if not os.path.exists(SAMPLE_DATA_PATH):
        return []
    with open(SAMPLE_DATA_PATH, "r") as f:
        return json.load(f)


# Parsed once at startup and reused to seed every new visitor's index -
# cheap since it's only 10 small documents, and avoids re-reading the
# file from disk on every new session.
SAMPLE_DOCS = _load_sample_docs()

IDLE_TIMEOUT_SECONDS = 30 * 60       # a session idle this long gets evicted
_SWEEP_INTERVAL_SECONDS = 5 * 60     # how often the background sweep checks

# Maps a session id (the opaque value stored in the cookie) to that
# visitor's own InvertedIndex, plus when it was last touched. A
# background thread (see _sweep_loop below) evicts anything idle past
# IDLE_TIMEOUT_SECONDS, so memory doesn't grow forever with visitors who
# left and never came back - the earlier version of this comment noted
# that as an open limitation; the sweep is what actually fixes it.
user_indexes: dict[str, InvertedIndex] = {}
session_last_active: dict[str, float] = {}
_sessions_lock = threading.Lock()


def _seed_new_index() -> InvertedIndex:
    idx = InvertedIndex()
    for doc in SAMPLE_DOCS:
        idx.add_document(doc["doc_id"], doc["text"])
    return idx


def get_current_index() -> InvertedIndex:
    """
    Each visitor gets their own private InvertedIndex, identified by a
    random id stored in a signed session cookie - the cookie only ever
    holds that opaque id, never any actual document data, and it can't
    be forged to read someone else's id (Flask signs it with secret_key).
    A document one visitor adds or uploads is only ever visible to
    requests carrying that same session cookie; nobody else's index
    knows it exists.

    Reloading the page keeps everything, since the same cookie comes
    back and resolves to the same index. Going idle for
    IDLE_TIMEOUT_SECONDS (see _sweep_loop) gets the underlying index
    evicted from memory entirely, so the next request with that same
    old cookie finds nothing and starts fresh, pre-seeded with the
    sample corpus again - same as a brand new visitor.
    """
    if "user_id" not in session:
        session["user_id"] = uuid.uuid4().hex
    user_id = session["user_id"]
    with _sessions_lock:
        if user_id not in user_indexes:
            user_indexes[user_id] = _seed_new_index()
        session_last_active[user_id] = time.time()
        return user_indexes[user_id]


def _evict_idle_sessions() -> None:
    """
    One pass of pruning sessions idle past IDLE_TIMEOUT_SECONDS. Pulled
    out as its own function (rather than inlined in the sleep loop) so
    tests can trigger a pass directly instead of waiting on a real
    background thread's sleep interval.
    """
    cutoff = time.time() - IDLE_TIMEOUT_SECONDS
    with _sessions_lock:
        idle_ids = [uid for uid, last in session_last_active.items() if last < cutoff]
        for uid in idle_ids:
            user_indexes.pop(uid, None)
            session_last_active.pop(uid, None)


def _sweep_loop() -> None:
    while True:
        time.sleep(_SWEEP_INTERVAL_SECONDS)
        _evict_idle_sessions()


# Daemon thread: doesn't block the process from exiting, and only makes
# sense with a single worker process holding these dicts in memory (the
# default for `gunicorn app:app` with no --workers flag, and for
# `python app.py`) - multiple worker processes would each run their own
# independent copy of this thread and these dicts, which isn't the
# right model for this in-memory design.
threading.Thread(target=_sweep_loop, daemon=True).start()


@app.route("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/documents", methods=["POST"])
def add_document():
    idx = get_current_index()
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text", "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    doc_id = body.get("doc_id") or str(uuid.uuid4())[:8]
    try:
        idx.add_document(doc_id, text)
    except ValueError as e:
        return jsonify({"error": str(e)}), 409
    return jsonify({"doc_id": doc_id, "stats": idx.stats()}), 201


@app.route("/api/documents/upload", methods=["POST"])
def upload_document():
    """
    Accepts a .docx or .pdf file (multipart/form-data, field name
    "file"), extracts its text, and indexes it exactly like a normal
    text document. Scanned PDFs (no real text layer) are rejected with
    a clear 422, not silently indexed as empty.
    """
    idx = get_current_index()
    if "file" not in request.files:
        return jsonify({"error": "file is required"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "no file selected"}), 400

    try:
        text = extract_text(file.filename, file.read())
    except UnsupportedFileType as e:
        return jsonify({"error": str(e)}), 400
    except NoExtractableText as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:  # corrupt/unreadable file, etc.
        return jsonify({"error": f"Could not read file: {e}"}), 400

    doc_id = request.form.get("doc_id") or str(uuid.uuid4())[:8]
    try:
        idx.add_document(doc_id, text)
    except ValueError as e:
        return jsonify({"error": str(e)}), 409

    return jsonify({
        "doc_id": doc_id,
        "filename": file.filename,
        "stats": idx.stats(),
    }), 201


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    idx = get_current_index()
    idx.remove_document(doc_id)
    return jsonify({"stats": idx.stats()})


@app.route("/api/search", methods=["GET"])
def search():
    idx = get_current_index()
    query = request.args.get("q", "").strip()
    limit = int(request.args.get("limit", 10))
    if not query:
        return jsonify({"error": "q param is required"}), 400
    detailed = idx.search_detailed(query, limit=limit)
    return jsonify({
        "query": query,
        "count": len(detailed["results"]),
        "results": detailed["results"],
        "mode": detailed["mode"],
        "corrected_terms": detailed["corrected_terms"],
    })


@app.route("/api/browse", methods=["GET"])
def browse():
    """
    Always sorted by match count first. Returns only documents that
    actually match, unless nothing matches at all - in that case it
    falls back to the closest documents by nearest-word edit distance.
    Supports pagination via limit/offset; powers the infinite-scrolling
    list in the UI. Pass correct=false to disable typo-tolerant fuzzy
    correction for terms with no exact match (used when the person
    declines a "did you mean" suggestion and wants the literal term).
    """
    idx = get_current_index()
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "q param is required"}), 400

    limit_param = request.args.get("limit", "5")
    limit = None
    if limit_param.lower() != "all":
        try:
            limit = int(limit_param)
            if limit < 1:
                raise ValueError
        except ValueError:
            return jsonify({"error": "limit must be a positive integer or 'all'"}), 400

    try:
        offset = int(request.args.get("offset", 0))
        if offset < 0:
            raise ValueError
    except ValueError:
        return jsonify({"error": "offset must be a non-negative integer"}), 400

    allow_correction = request.args.get("correct", "true").lower() != "false"

    result = idx.browse(query, limit=limit, offset=offset, allow_typo_correction=allow_correction)
    return jsonify({
        "query": query,
        "count": len(result["results"]),
        "total": result["total"],
        "has_more": offset + len(result["results"]) < result["total"],
        "results": result["results"],
        "result_kind": result["result_kind"],
        "corrected_terms": result["corrected_terms"],
    })


@app.route("/api/stats", methods=["GET"])
def stats():
    return jsonify(get_current_index().stats())


if __name__ == "__main__":
    # threaded=True lets Flask's dev server handle concurrent requests,
    # which is what actually exercises the InvertedIndex's internal lock.
    app.run(debug=True, port=5000, threaded=True)