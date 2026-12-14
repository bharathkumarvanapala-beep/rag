import math
import time

from .chunking import split_text_detailed


class ChunkExperimentService:
    def __init__(self, embedder, retrieval, catalog):
        self.embedder = embedder
        self.retrieval = retrieval
        self.catalog = catalog

    def compare(
        self,
        document_id: str,
        query: str,
        chunk_size: int,
        overlap: int,
        top_k: int,
    ) -> dict:
        if not query.strip():
            raise ValueError("Enter a question to compare retrieval results")
        if chunk_size < 50 or chunk_size > 4000:
            raise ValueError("Chunk size must be between 50 and 4000 characters")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")

        document = self.catalog.get_document(document_id)
        if not document:
            raise ValueError("Document not found")

        baseline = self.retrieval.retrieve(
            query,
            limit=top_k,
            document_id=document_id,
        )
        chunk_start = time.perf_counter()
        chunks = split_text_detailed(
            document["extracted_text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk in chunks:
            chunk["page_numbers"] = [
                page["page_number"]
                for page in document["pages"]
                if chunk["start_char"] < page["end_char"]
                and chunk["end_char"] > page["start_char"]
            ]
        chunk_time_ms = (time.perf_counter() - chunk_start) * 1000

        embedding_start = time.perf_counter()
        chunk_vectors = self.embedder.embed_documents(
            [chunk["text"] for chunk in chunks]
        )
        query_vector = self.embedder.embed_query(query)
        embedding_time_ms = (time.perf_counter() - embedding_start) * 1000

        ranked_chunks = []
        for index, (chunk, vector) in enumerate(zip(chunks, chunk_vectors), start=1):
            ranked_chunks.append(
                {
                    "id": f"preview:{document_id}:{index - 1}",
                    "index": index - 1,
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "character_count": chunk["character_count"],
                    "word_count": chunk["word_count"],
                    "overlap_chars": chunk["overlap_chars"],
                    "page_numbers": chunk["page_numbers"],
                    "vector_dimensions": len(vector),
                    "vector_preview": vector[:12],
                    "distance": self._cosine_distance(query_vector, vector),
                }
            )
        ranked_chunks.sort(key=lambda item: item["distance"])
        for rank, match in enumerate(ranked_chunks, start=1):
            match["rank"] = rank

        return {
            "document_id": document_id,
            "filename": document["filename"],
            "query": query,
            "top_k": top_k,
            "metric": "cosine distance (lower is closer; not a confidence score)",
            "embedding_model": self.embedder.model_name,
            "vector_dimensions": len(query_vector),
            "query_vector_preview": query_vector[:12],
            "baseline": {
                "chunk_size": document["chunk_size"],
                "overlap": document["chunk_overlap"],
                "chunks_total": document["chunk_count"],
                "results": baseline["matches"],
            },
            "experiment": {
                "stored": False,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "chunks_total": len(chunks),
                "results": ranked_chunks[:top_k],
            },
            "pipeline": [
                {
                    "id": "rechunk",
                    "name": "Re-chunk in memory",
                    "purpose": "Try different boundaries without changing stored document chunks.",
                    "status": "complete",
                    "input": {
                        "document_id": document_id,
                        "chunk_size": chunk_size,
                        "overlap": overlap,
                    },
                    "output": {
                        "chunk_count": len(chunks),
                        "first_chunk": chunks[0]["text"] if chunks else None,
                    },
                    "duration_ms": round(chunk_time_ms, 3),
                    "error": None,
                },
                {
                    "id": "preview_embedding",
                    "name": "Embed preview chunks",
                    "purpose": "Create real vectors for the preview using the configured local model.",
                    "status": "complete",
                    "input": {
                        "chunk_count": len(chunks),
                        "model": self.embedder.model_name,
                    },
                    "output": {
                        "vector_count": len(chunk_vectors),
                        "dimensions": len(query_vector),
                        "query_vector_preview": query_vector[:12],
                    },
                    "duration_ms": round(embedding_time_ms, 3),
                    "error": None,
                },
                {
                    "id": "compare_retrieval",
                    "name": "Compare Top-K results",
                    "purpose": "Rank preview vectors against the query and compare to stored Chroma results.",
                    "status": "complete",
                    "input": {"query": query, "top_k": top_k},
                    "output": {
                        "stored_chunk_ids": [
                            item["id"] for item in baseline["matches"]
                        ],
                        "preview_chunk_ids": [
                            item["id"] for item in ranked_chunks[:top_k]
                        ],
                    },
                    "duration_ms": round(baseline["retrieval_time_ms"], 3),
                    "error": None,
                },
            ],
        }

    @staticmethod
    def _cosine_distance(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 1.0
        return 1.0 - dot / (left_norm * right_norm)
