import io

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter
from reportlab.pdfgen import canvas

import app as app_module


def _make_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_text_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(300, 300))
    c.drawString(20, 280, text)
    c.save()
    return buf.getvalue()


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def client():
    # Give this test client a fixed, pre-registered session id pointing
    # at a totally empty InvertedIndex - this bypasses the normal
    # sample-corpus auto-seeding that a real new visitor would get, so
    # existing tests can assert exact document counts without the 10
    # sample docs mixed in.
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = "test-user"
        app_module.user_indexes["test-user"] = app_module.InvertedIndex()
        yield client
    app_module.user_indexes.pop("test-user", None)


def test_add_document_returns_doc_id_and_stats(client):
    resp = client.post("/api/documents", json={"text": "cats are great pets"})
    assert resp.status_code == 201
    data = resp.get_json()
    assert "doc_id" in data
    assert data["stats"]["documents"] == 1


def test_add_document_with_explicit_id(client):
    resp = client.post("/api/documents", json={"text": "hello world", "doc_id": "my-doc"})
    assert resp.status_code == 201
    assert resp.get_json()["doc_id"] == "my-doc"


def test_add_document_missing_text_returns_400(client):
    resp = client.post("/api/documents", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_add_document_blank_text_returns_400(client):
    resp = client.post("/api/documents", json={"text": "   "})
    assert resp.status_code == 400


def test_add_duplicate_doc_id_returns_409(client):
    client.post("/api/documents", json={"text": "first", "doc_id": "dup"})
    resp = client.post("/api/documents", json={"text": "second", "doc_id": "dup"})
    assert resp.status_code == 409


def test_search_returns_matching_document(client):
    client.post("/api/documents", json={"text": "the quick brown fox", "doc_id": "d1"})
    resp = client.get("/api/search?q=fox")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 1
    assert data["results"][0]["doc_id"] == "d1"


def test_search_missing_query_param_returns_400(client):
    resp = client.get("/api/search")
    assert resp.status_code == 400


def test_search_no_matches_returns_empty_results(client):
    client.post("/api/documents", json={"text": "unrelated content", "doc_id": "d1"})
    resp = client.get("/api/search?q=nonexistent")
    data = resp.get_json()
    assert data["count"] == 0
    assert data["results"] == []

def test_search_respects_limit_param(client):
    for i in range(5):
        client.post("/api/documents", json={"text": "shared_term here", "doc_id": f"d{i}"})
    resp = client.get("/api/search?q=shared_term&limit=2")
    assert resp.get_json()["count"] == 2


def test_delete_document_removes_it_from_search(client):
    client.post("/api/documents", json={"text": "temporary content", "doc_id": "temp"})
    client.delete("/api/documents/temp")
    resp = client.get("/api/search?q=temporary")
    assert resp.get_json()["count"] == 0


def test_delete_nonexistent_document_does_not_error(client):
    resp = client.delete("/api/documents/does-not-exist")
    assert resp.status_code == 200


def test_stats_endpoint_reflects_indexed_documents(client):
    client.post("/api/documents", json={"text": "one two three", "doc_id": "d1"})
    client.post("/api/documents", json={"text": "four five six", "doc_id": "d2"})
    resp = client.get("/api/stats")
    data = resp.get_json()
    assert data["documents"] == 2
    assert data["vocabulary_size"] == 6


def test_home_route_serves_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Full-Text Search Engine" in resp.data


def test_search_reports_ranked_mode_for_plain_query(client):
    client.post("/api/documents", json={"text": "cats and dogs", "doc_id": "d1"})
    resp = client.get("/api/search?q=cats")
    assert resp.get_json()["mode"] == "ranked"


def test_search_reports_boolean_mode_for_operator_query(client):
    client.post("/api/documents", json={"text": "cats and dogs", "doc_id": "d1"})
    resp = client.get("/api/search?q=cats+AND+dogs")
    assert resp.get_json()["mode"] == "boolean"


def test_search_exposes_typo_corrections(client):
    client.post("/api/documents", json={"text": "cats are wonderful", "doc_id": "d1"})
    resp = client.get("/api/search?q=catz")
    data = resp.get_json()
    assert "catz" in data["corrected_terms"]


def test_search_phrase_query_via_api(client):
    client.post("/api/documents", json={"text": "machine learning is powerful", "doc_id": "d1"})
    client.post("/api/documents", json={"text": "machine parts and learning curves", "doc_id": "d2"})
    resp = client.get('/api/search?q="machine+learning"')
    data = resp.get_json()
    assert data["count"] == 1
    assert data["results"][0]["doc_id"] == "d1"


def test_browse_pads_with_fallback_fill_when_few_real_matches(client):
    client.post("/api/documents", json={"text": "cats are great", "doc_id": "d1"})
    client.post("/api/documents", json={"text": "totally unrelated content", "doc_id": "d2"})
    resp = client.get("/api/browse?q=cats&limit=all")
    data = resp.get_json()
    assert data["count"] == 2  # both docs shown, not just the real match
    assert data["total"] == 2
    assert data["has_more"] is False
    assert data["result_kind"] == "matches"
    assert data["results"][0]["doc_id"] == "d1"
    assert data["results"][0]["total_matches"] > 0
    assert data["results"][1]["doc_id"] == "d2"
    assert data["results"][1]["total_matches"] == 0
    assert "score" in data["results"][1]


def test_browse_missing_query_returns_400(client):
    resp = client.get("/api/browse")
    assert resp.status_code == 400


def test_browse_sorts_by_matches_via_api(client):
    client.post("/api/documents", json={"text": "cats cats cats", "doc_id": "many"})
    client.post("/api/documents", json={"text": "cats once here", "doc_id": "one"})
    resp = client.get("/api/browse?q=cats&limit=all")
    data = resp.get_json()
    assert data["results"][0]["doc_id"] == "many"


def test_browse_falls_back_when_nothing_matches_via_api(client):
    client.post("/api/documents", json={"text": "totally unrelated content", "doc_id": "d1"})
    client.post("/api/documents", json={"text": "something else entirely", "doc_id": "d2"})
    resp = client.get("/api/browse?q=cats")
    data = resp.get_json()
    assert data["result_kind"] == "closest_fallback"
    assert data["count"] == 2  # every doc shown, since nothing matched at all


def test_browse_correct_true_by_default_via_api(client):
    client.post("/api/documents", json={"text": "cats are wonderful", "doc_id": "d1"})
    resp = client.get("/api/browse?q=rats")
    data = resp.get_json()
    assert data["corrected_terms"] == {"rats": ["cats"]}


def test_browse_correct_false_disables_correction_via_api(client):
    client.post("/api/documents", json={"text": "cats are wonderful", "doc_id": "d1"})
    resp = client.get("/api/browse?q=rats&correct=false")
    data = resp.get_json()
    assert data["corrected_terms"] == {}
    assert data["result_kind"] == "closest_fallback"
    assert all(r["total_matches"] == 0 for r in data["results"])


def test_browse_default_limit_is_five(client):
    for i in range(8):
        client.post("/api/documents", json={"text": f"cats appear here {i}", "doc_id": f"d{i}"})
    resp = client.get("/api/browse?q=cats")
    data = resp.get_json()
    assert data["count"] == 5
    assert data["total"] == 8
    assert data["has_more"] is True


def test_browse_offset_paginates_correctly(client):
    for i in range(8):
        client.post("/api/documents", json={"text": f"cats appear here {i}", "doc_id": f"d{i}"})
    page1 = client.get("/api/browse?q=cats&limit=5&offset=0").get_json()
    page2 = client.get("/api/browse?q=cats&limit=5&offset=5").get_json()
    assert page1["has_more"] is True
    assert page2["has_more"] is False
    assert len(page2["results"]) == 3  # remaining 3 of 8


def test_browse_rejects_invalid_limit(client):
    client.post("/api/documents", json={"text": "cats are great", "doc_id": "d1"})
    resp = client.get("/api/browse?q=cats&limit=notanumber")
    assert resp.status_code == 400


def test_browse_rejects_negative_offset(client):
    client.post("/api/documents", json={"text": "cats are great", "doc_id": "d1"})
    resp = client.get("/api/browse?q=cats&offset=-1")
    assert resp.status_code == 400


# ---------- file upload ----------

def test_upload_docx_indexes_extracted_text(client):
    data = _make_docx_bytes("Cats are wonderful independent animals.")
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "report.docx")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    doc_id = resp.get_json()["doc_id"]
    search_resp = client.get("/api/search?q=cats")
    assert search_resp.get_json()["results"][0]["doc_id"] == doc_id


def test_upload_pdf_with_text_indexes_extracted_text(client):
    data = _make_text_pdf_bytes("Machine learning is powerful.")
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "notes.pdf")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    doc_id = resp.get_json()["doc_id"]
    search_resp = client.get("/api/search?q=machine")
    assert search_resp.get_json()["results"][0]["doc_id"] == doc_id


def test_upload_scanned_pdf_returns_422_with_clear_message(client):
    data = _make_blank_pdf_bytes()
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "scanned.pdf")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 422
    assert "scanned" in resp.get_json()["error"].lower()


def test_upload_unsupported_file_type_returns_400(client):
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"plain text"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_upload_missing_file_field_returns_400(client):
    resp = client.post("/api/documents/upload", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_upload_empty_filename_returns_400(client):
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"data"), "")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_upload_with_explicit_doc_id(client):
    data = _make_docx_bytes("Some content.")
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "report.docx"), "doc_id": "my-report"},
        content_type="multipart/form-data",
    )
    assert resp.get_json()["doc_id"] == "my-report"


def test_upload_duplicate_doc_id_returns_409(client):
    data = _make_docx_bytes("First upload.")
    client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "a.docx"), "doc_id": "dup"},
        content_type="multipart/form-data",
    )
    resp = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(data), "b.docx"), "doc_id": "dup"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 409


# ---------- per-visitor session isolation ----------

def test_two_clients_get_independent_indexes():
    # Two separate test clients simulate two separate visitors - each
    # gets its own cookie on first request, so they should never see
    # each other's documents.
    client_a = app_module.app.test_client()
    client_b = app_module.app.test_client()

    client_a.post("/api/documents", json={"text": "secret document from client A", "doc_id": "a-doc"})

    resp_a = client_a.get("/api/search?q=secret")
    resp_b = client_b.get("/api/search?q=secret")

    assert resp_a.get_json()["count"] == 1
    assert resp_b.get_json()["count"] == 0


def test_new_visitor_session_starts_seeded_with_sample_corpus():
    # A brand new client (no pre-registered empty index, unlike the
    # `client` fixture) should get the real onboarding experience: the
    # sample corpus, not an empty index.
    fresh_client = app_module.app.test_client()
    resp = fresh_client.get("/api/stats")
    assert resp.get_json()["documents"] == len(app_module.SAMPLE_DOCS)


def test_same_client_reuses_its_own_index_across_requests():
    # The session cookie should persist across requests from the same
    # client, so a document added in one request is still there later -
    # this is what actually makes "add a document, then search for it"
    # work at all for a real visitor.
    client = app_module.app.test_client()
    client.post("/api/documents", json={"text": "persistent test document", "doc_id": "p1"})
    resp = client.get("/api/search?q=persistent")
    assert resp.get_json()["count"] == 1


def test_deleting_a_document_only_affects_the_deleting_clients_index():
    client_a = app_module.app.test_client()
    client_b = app_module.app.test_client()

    client_a.post("/api/documents", json={"text": "shared-named doc", "doc_id": "shared-id"})
    client_b.post("/api/documents", json={"text": "different content entirely", "doc_id": "shared-id-b"})

    client_a.delete("/api/documents/shared-id")

    stats_a = client_a.get("/api/stats").get_json()
    stats_b = client_b.get("/api/stats").get_json()

    # client A's delete shouldn't touch client B's document count at all
    assert stats_b["documents"] == len(app_module.SAMPLE_DOCS) + 1


# ---------- idle session timeout ----------

def test_reload_within_timeout_keeps_the_session(client):
    # A "reload" is just another request with the same cookie - as long
    # as it's within the idle window, nothing should be evicted.
    client.post("/api/documents", json={"text": "still here after reload", "doc_id": "keep-me"})
    resp = client.get("/api/search?q=reload")
    assert resp.get_json()["count"] == 1


def test_idle_session_gets_evicted_and_resets_on_next_request():
    fresh_client = app_module.app.test_client()
    fresh_client.post("/api/documents", json={"text": "will be evicted", "doc_id": "temp-doc"})

    # find this client's session id so we can force it to look idle,
    # without waiting 30 real minutes
    with fresh_client.session_transaction() as sess:
        user_id = sess["user_id"]
    assert user_id in app_module.user_indexes

    app_module.session_last_active[user_id] = 0  # far in the past
    app_module._evict_idle_sessions()

    assert user_id not in app_module.user_indexes
    assert user_id not in app_module.session_last_active

    # next request with the same cookie should start fresh, not error,
    # and not remember the evicted document
    resp = fresh_client.get("/api/search?q=evicted")
    assert resp.get_json()["count"] == 0
    stats = fresh_client.get("/api/stats").get_json()
    assert stats["documents"] == len(app_module.SAMPLE_DOCS)


def test_recently_active_session_survives_a_sweep_pass():
    fresh_client = app_module.app.test_client()
    fresh_client.post("/api/documents", json={"text": "should survive", "doc_id": "survivor"})

    with fresh_client.session_transaction() as sess:
        user_id = sess["user_id"]

    app_module._evict_idle_sessions()  # a real sweep pass, no manual timestamp tampering

    assert user_id in app_module.user_indexes
    resp = fresh_client.get("/api/search?q=survive")
    assert resp.get_json()["count"] == 1


def test_evict_idle_sessions_does_not_touch_active_test_fixture_session(client):
    # Guard against the sweep ever accidentally wiping the `client`
    # fixture's own pre-registered "test-user" session out from under
    # other tests, since get_current_index() just updated its timestamp.
    client.get("/api/stats")
    app_module._evict_idle_sessions()
    assert "test-user" in app_module.user_indexes