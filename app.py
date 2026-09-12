"""
Flask API around the InvertedIndex.

Run:
    pip install -r requirements.txt
    python app.py

Then open http://localhost:5000
"""

import json
import os
import uuid

from flask import Flask, jsonify, request, send_from_directory

from search_engine import InvertedIndex
from file_extract import extract_text, UnsupportedFileType, NoExtractableText

app = Flask(__name__, static_folder="static", static_url_path="")
index = InvertedIndex()

SAMPLE_DATA_PATH = os.path.join(os.path.dirname(__file__), "sample_corpus.json")


def load_sample_corpus() -> None:
    if not os.path.exists(SAMPLE_DATA_PATH):
        return
    with open(SAMPLE_DATA_PATH, "r") as f:
        docs = json.load(f)
    for doc in docs:
        index.add_document(doc["doc_id"], doc["text"])


# Called at import time, not just under `if __name__ == "__main__"`, since
# a production WSGI server (gunicorn) imports this module rather than
# executing it directly - the __main__ block below never runs in that
# case, so the sample corpus would silently never get loaded otherwise.
load_sample_corpus()


@app.route("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/documents", methods=["POST"])
def add_document():
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text", "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    doc_id = body.get("doc_id") or str(uuid.uuid4())[:8]
    try:
        index.add_document(doc_id, text)
    except ValueError as e:
        return jsonify({"error": str(e)}), 409
    return jsonify({"doc_id": doc_id, "stats": index.stats()}), 201


@app.route("/api/documents/upload", methods=["POST"])
def upload_document():
    """
    Accepts a .docx or .pdf file (multipart/form-data, field name
    "file"), extracts its text, and indexes it exactly like a normal
    text document. Scanned PDFs (no real text layer) are rejected with
    a clear 422, not silently indexed as empty.
    """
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
        index.add_document(doc_id, text)
    except ValueError as e:
        return jsonify({"error": str(e)}), 409

    return jsonify({
        "doc_id": doc_id,
        "filename": file.filename,
        "stats": index.stats(),
    }), 201


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    index.remove_document(doc_id)
    return jsonify({"stats": index.stats()})


@app.route("/api/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    limit = int(request.args.get("limit", 10))
    if not query:
        return jsonify({"error": "q param is required"}), 400
    detailed = index.search_detailed(query, limit=limit)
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

    result = index.browse(query, limit=limit, offset=offset, allow_typo_correction=allow_correction)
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
    return jsonify(index.stats())


if __name__ == "__main__":
    # threaded=True lets Flask's dev server handle concurrent requests,
    # which is what actually exercises the InvertedIndex's internal lock.
    app.run(debug=True, port=5000, threaded=True)