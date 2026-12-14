import hashlib

from rag_app.config import Settings
from rag_app.experiments import ChunkExperimentService
from rag_app.ingestion import DocumentIngestor
from rag_app.retrieval import RetrievalService
from rag_app.vector_store import VectorStore


class TokenEmbedder:
    model_name = "test-token-embedding"

    def __init__(self, dimensions=64):
        self.dimensions = dimensions

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            index = int.from_bytes(
                hashlib.blake2b(token.encode(), digest_size=2).digest(), "big"
            ) % self.dimensions
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector


def make_pipeline(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "rag-data",
        chunk_size=160,
        chunk_overlap=20,
        max_cosine_distance=1.0,
    )
    settings.prepare()
    embedder = TokenEmbedder()
    store = VectorStore(settings.chroma_dir)
    ingestor = DocumentIngestor(settings, embedder, store)
    retrieval = RetrievalService(embedder, store, settings)
    return settings, store, ingestor, retrieval


def test_ingestion_extracts_chunks_and_saves_source(tmp_path):
    settings, store, ingestor, _ = make_pipeline(tmp_path)

    result = ingestor.ingest(
        "guide.txt",
        b"RAG retrieves relevant passages before a language model writes an answer.",
    )

    assert result["filename"] == "guide.txt"
    assert result["chunks"] == 1
    assert store.get_document_chunks(result["id"])[0]["text"].startswith("RAG")
    assert list(settings.uploads_dir.glob(f"{result['id']}.*"))
    assert [stage["id"] for stage in result["pipeline"]] == [
        "upload",
        "extraction",
        "chunking",
        "embedding",
        "storage",
        "catalog",
    ]
    document = ingestor.catalog.get_document(result["id"])
    assert document["extraction_status"] == "complete"
    assert document["extracted_text"].startswith("RAG")
    assert document["pipeline"][-1]["id"] == "catalog"
    assert document["pipeline"][-1]["duration_ms"] >= 0
    chunk = store.get_document_chunks(result["id"])[0]
    assert chunk["start_char"] == 0
    assert chunk["word_count"] > 0
    assert chunk["vector_dimensions"] == 64


def test_retrieval_returns_matching_source_and_distance(tmp_path):
    _, store, ingestor, retrieval = make_pipeline(tmp_path)
    document = ingestor.ingest(
        "orchard.txt",
        b"Apple trees grow fruit in an orchard during the summer season.",
    )

    result = retrieval.retrieve("apple fruit orchard")

    assert result["relevant_matches"]
    match = result["relevant_matches"][0]
    assert match["metadata"]["document_id"] == document["id"]
    assert match["metadata"]["filename"] == "orchard.txt"
    assert isinstance(match["distance"], float)


def test_vectors_survive_store_reopen(tmp_path):
    _, store, ingestor, _ = make_pipeline(tmp_path)
    document = ingestor.ingest("persist.txt", b"Persistent vector storage works.")
    reopened = VectorStore(tmp_path / "rag-data" / "chroma")

    assert reopened.get_document_chunks(document["id"])[0]["text"] == (
        "Persistent vector storage works."
    )
    assert store.list_documents()[0]["filename"] == "persist.txt"


def test_delete_removes_document_chunks_and_uploaded_file(tmp_path):
    settings, store, ingestor, _ = make_pipeline(tmp_path)
    document = ingestor.ingest("delete.txt", b"This document can be deleted.")
    uploaded_file = next(settings.uploads_dir.glob(f"{document['id']}.*"))

    assert ingestor.delete(document["id"]) == 1
    assert not uploaded_file.exists()
    assert store.get_document_chunks(document["id"]) == []
    assert store.list_documents() == []


def test_chunk_experiment_compares_real_vectors_without_reindexing(tmp_path):
    _, store, ingestor, retrieval = make_pipeline(tmp_path)
    document = ingestor.ingest(
        "experiment.txt",
        b"Chunk overlap keeps context at passage boundaries. Retrieval ranks passages by vector distance.",
    )
    experiment = ChunkExperimentService(
        ingestor.embedder,
        retrieval,
        ingestor.catalog,
    )
    records_before = store.count()

    result = experiment.compare(
        document_id=document["id"],
        query="Why use overlap at chunk boundaries?",
        chunk_size=60,
        overlap=10,
        top_k=2,
    )

    assert result["baseline"]["results"]
    assert result["experiment"]["results"]
    assert result["experiment"]["stored"] is False
    assert result["experiment"]["results"][0]["id"].startswith("preview:")
    assert store.count() == records_before
