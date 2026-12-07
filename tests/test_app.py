from fastapi.testclient import TestClient

import app


def test_startup_with_blank_documents(monkeypatch, tmp_path):
    (tmp_path / "blank.md").write_text(" \n", encoding="utf-8")
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "kb", app.KnowledgeBase())

    with TestClient(app.app) as client:
        assert client.get("/health").json() == {"status": "ok", "indexed_chunks": 0}
