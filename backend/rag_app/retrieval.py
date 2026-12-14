import time


class RetrievalService:
    def __init__(self, embedder, store, settings):
        self.embedder = embedder
        self.store = store
        self.settings = settings

    def retrieve(
        self,
        query: str,
        limit: int | None = None,
        document_id: str | None = None,
    ) -> dict:
        if not query.strip():
            raise ValueError("Enter a question or search phrase")

        top_k = limit or self.settings.retrieval_limit
        query_embedding = None
        embedding_time_ms = 0.0
        retrieval_time_ms = 0.0
        matches = []
        if self.store.count():
            embedding_start = time.perf_counter()
            query_embedding = self.embedder.embed_query(query)
            embedding_time_ms = (time.perf_counter() - embedding_start) * 1000
            retrieval_start = time.perf_counter()
            matches = self.store.query(
                embedding=query_embedding,
                limit=top_k,
                document_id=document_id,
            )
            retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000
        for rank, match in enumerate(matches, start=1):
            match["relevant"] = (
                match["distance"] <= self.settings.max_cosine_distance
            )
            match["rank"] = rank
        return {
            "query": query,
            "metric": "cosine distance (lower is closer; not a confidence score)",
            "top_k": top_k,
            "document_id": document_id,
            "embedding_model": self.embedder.model_name,
            "query_embedding": query_embedding,
            "query_vector_dimensions": len(query_embedding) if query_embedding else 0,
            "query_vector_preview": query_embedding[:12] if query_embedding else [],
            "embedding_time_ms": round(embedding_time_ms, 3),
            "retrieval_time_ms": round(retrieval_time_ms, 3),
            "relevance_threshold": self.settings.max_cosine_distance,
            "matches": matches,
            "relevant_matches": [match for match in matches if match["relevant"]],
        }
