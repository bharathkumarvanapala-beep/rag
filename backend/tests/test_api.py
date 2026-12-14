from fastapi.testclient import TestClient

from rag_app.config import Settings
from rag_app import main
from rag_app.generation import GenerationUnavailable


class FixedEmbedder:
    model_name = "test-fixed-embedding"

    def __init__(self, _models_dir):
        pass

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, _text):
        return [1.0, 0.0]


def test_query_without_relevant_documents_is_explicit(tmp_path):
    app = main.create_app(Settings(data_dir=tmp_path / "rag-data"))

    with TestClient(app) as client:
        home = client.get("/")
        script = client.get("/static/app.js")
        response = client.post(
            "/api/query",
            json={"question": "What do the documents say?"},
        )

    assert home.status_code == 200 and "RAG Learning Lab" in home.text
    assert script.status_code == 200 and "Run pipeline" in script.text
    assert response.status_code == 200
    result = response.json()
    assert result["generation_status"] == "not_enough_relevant_context"
    assert result["answer"] == (
        "I couldn't find relevant information in the indexed documents."
    )
    assert result["sources"] == []


def test_observation_endpoints_trace_real_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EmbeddingService", FixedEmbedder)

    def unavailable(_self, _prepared):
        raise GenerationUnavailable("Test Ollama is unavailable")

    monkeypatch.setattr(main.OllamaGenerator, "generate", unavailable)
    app = main.create_app(Settings(data_dir=tmp_path / "rag-data"))

    with TestClient(app) as client:
        upload = client.post(
            "/api/documents",
            data={"chunk_size": "80", "overlap": "10"},
            files={"file": ("notes.txt", b"Overlap keeps source context together.", "text/plain")},
        )
        assert upload.status_code == 201, upload.text
        document_id = upload.json()["id"]
        inspection = client.get(f"/api/documents/{document_id}/inspection")
        chunks = client.get(f"/api/documents/{document_id}/chunks?limit=5")
        query = client.post(
            "/api/query",
            json={"question": "Why use overlap?", "top_k": 1},
        )
        architecture = client.get("/api/architecture")
        vector_store = client.get("/api/vector-store")
        latest = client.get("/api/operations/latest")
        app.state.catalog.delete_document(document_id)
        restored = client.get(f"/api/documents/{document_id}/inspection")
        removed = client.delete(f"/api/documents/{document_id}")

    assert inspection.json()["document"]["extraction_status"] == "complete"
    assert "Overlap keeps source context together." in inspection.json()["extracted_text"]
    chunk = chunks.json()["chunks"][0]
    assert chunk["id"].startswith(f"{document_id}:")
    assert chunk["vector_dimensions"] == 2
    assert query.json()["sources"][0]["id"] == chunk["id"]
    assert query.json()["llm_inspector"]["request_sent"] is False
    assert query.json()["llm_inspector"]["request_payload"]["system"]
    assert query.json()["pipeline"][-1]["status"] == "unavailable"
    assert architecture.json()["components"]
    assert vector_store.json()["collection"] == "documents"
    assert latest.json()["operation"]["operation_type"] == "query"
    assert restored.status_code == 200
    assert restored.json()["document"]["extraction_status"] == "reconstructed"
    assert restored.json()["document"]["pipeline"][0]["status"] == "not_recorded"
    assert removed.json()["deleted_chunks"] == 1


def test_failed_extraction_returns_failed_stage_and_reason(tmp_path):
    app = main.create_app(Settings(data_dir=tmp_path / "rag-data"))

    with TestClient(app) as client:
        response = client.post(
            "/api/documents",
            files={"file": ("invalid.txt", b"\xff", "text/plain")},
        )

    assert response.status_code == 400
    result = response.json()
    assert result["pipeline"][-1]["id"] == "extraction"
    assert result["pipeline"][-1]["status"] == "failed"
    assert "UTF-8" in result["pipeline"][-1]["error"]
