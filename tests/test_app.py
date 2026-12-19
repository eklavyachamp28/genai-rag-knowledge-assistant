from fastapi.testclient import TestClient

import app


def test_startup_with_blank_documents(monkeypatch, tmp_path):
    (tmp_path / "blank.md").write_text(" \n", encoding="utf-8")
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        assert client.get("/health").json() == {"status": "ok", "indexed_chunks": 0}


def test_startup_distinguishes_files_with_the_same_name(monkeypatch, tmp_path):
    for subdirectory in ("billing", "shipping"):
        folder = tmp_path / subdirectory
        folder.mkdir()
        (folder / "policy.md").write_text(
            f"{subdirectory} policy applies to orders", encoding="utf-8"
        )
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        result = client.post("/ask", json={"question": "policy orders", "top_k": 2})
        assert result.status_code == 200
        assert {item["source"] for item in result.json()["citations"]} == {
            "billing/policy.md", "shipping/policy.md"
        }


def test_unrelated_question_returns_no_citations(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        ingestion = client.post("/ingest", json={"documents": [
            {"name": "shipping.md", "text": "Orders ship every Monday."}
        ]})
        assert ingestion.status_code == 200
        result = client.post("/ask", json={"question": "How do volcanoes erupt?"})
        assert result.status_code == 200
        assert result.json()["citations"] == []


def test_startup_skips_documents_without_indexable_terms(monkeypatch, tmp_path):
    (tmp_path / "stopwords.md").write_text("the and is", encoding="utf-8")
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        assert client.get("/health").json() == {"status": "ok", "indexed_chunks": 0}


def test_question_before_ingestion_reports_missing_index(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        response = client.post("/ask", json={"question": "What is the policy?"})

    assert response.status_code == 400
    assert "ingest" in response.json()["detail"].lower()
