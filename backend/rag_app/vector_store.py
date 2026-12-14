import uuid

import chromadb


class VectorStore:
    collection_name = "documents"

    def __init__(self, storage_dir):
        self.client = chromadb.PersistentClient(path=str(storage_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> list[str]:
        identifiers = [
            f"{document_id}:{index}:{uuid.uuid4().hex[:12]}"
            for index in range(len(chunks))
        ]
        self.collection.add(
            ids=identifiers,
            documents=[chunk["text"] for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "chunk_id": identifiers[index],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "character_count": chunk["character_count"],
                    "word_count": chunk["word_count"],
                    "overlap_chars": chunk["overlap_chars"],
                    "chunk_size": chunk["chunk_size"],
                    "chunk_overlap": chunk["chunk_overlap"],
                    "page_numbers": ",".join(
                        str(page) for page in chunk["page_numbers"]
                    ),
                }
                for index, chunk in enumerate(chunks)
            ],
        )
        return identifiers

    def query(
        self,
        embedding: list[float],
        limit: int,
        document_id: str | None = None,
    ) -> list[dict]:
        filters = {"document_id": document_id} if document_id else None
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=limit,
            where=filters,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        identifiers = result["ids"][0]
        return [
            {
                "id": identifier,
                "text": text,
                "metadata": metadata,
                "distance": float(distance),
            }
            for identifier, text, metadata, distance in zip(
                identifiers, documents, metadatas, distances
            )
        ]

    def count(self) -> int:
        return self.collection.count()

    def list_documents(self) -> list[dict]:
        records = self.collection.get(include=["metadatas"])
        documents = {}
        for metadata in records["metadatas"]:
            document_id = metadata["document_id"]
            if document_id not in documents:
                documents[document_id] = {
                    "id": document_id,
                    "filename": metadata["filename"],
                    "chunks": 0,
                }
            documents[document_id]["chunks"] += 1
        return sorted(documents.values(), key=lambda item: item["filename"].lower())

    def get_document_chunks(
        self,
        document_id: str,
        include_vectors: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict]:
        index_records = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        ordered_ids = [
            identifier
            for identifier, _ in sorted(
                zip(index_records["ids"], index_records["metadatas"]),
                key=lambda item: item[1]["chunk_index"],
            )
        ]
        selected_ids = (
            ordered_ids[offset : offset + limit] if limit is not None else ordered_ids
        )
        if not selected_ids:
            return []
        records = self.collection.get(
            ids=selected_ids,
            include=["documents", "metadatas", "embeddings"],
        )
        positions = {identifier: index for index, identifier in enumerate(records["ids"])}
        chunks = []
        for identifier in selected_ids:
            index = positions[identifier]
            text = records["documents"][index]
            metadata = records["metadatas"][index]
            item = {
                "id": identifier,
                "text": text,
                "index": metadata["chunk_index"],
                "start_char": metadata.get("start_char"),
                "end_char": metadata.get("end_char"),
                "character_count": metadata.get("character_count", len(text)),
                "word_count": metadata.get("word_count", len(text.split())),
                "overlap_chars": metadata.get("overlap_chars"),
                "chunk_size": metadata.get("chunk_size"),
                "chunk_overlap": metadata.get("chunk_overlap"),
                "page_numbers": (
                    [
                        int(page)
                        for page in metadata.get("page_numbers", "").split(",")
                        if page
                    ]
                    if "page_numbers" in metadata
                    else None
                ),
            }
            vector = records["embeddings"][index].tolist()
            item["vector_dimensions"] = len(vector)
            item["vector_preview"] = vector[:12]
            if include_vectors:
                item["vector"] = vector
            chunks.append(item)
        return chunks

    def get_chunk(self, chunk_id: str) -> dict | None:
        record = self.collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )
        if not record["ids"]:
            return None
        return {
            "id": record["ids"][0],
            "text": record["documents"][0],
            "metadata": record["metadatas"][0],
        }

    def get_vector(self, chunk_id: str) -> list[float] | None:
        records = self.collection.get(ids=[chunk_id], include=["embeddings"])
        if not records["ids"]:
            return None
        return records["embeddings"][0].tolist()

    def explore_records(self, limit: int = 25, offset: int = 0) -> dict:
        records = self.collection.get(
            limit=limit,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        items = []
        for index, identifier in enumerate(records["ids"]):
            vector = records["embeddings"][index].tolist()
            items.append(
                {
                    "id": identifier,
                    "text": records["documents"][index],
                    "metadata": records["metadatas"][index],
                    "vector_dimensions": len(vector),
                    "vector_preview": vector[:12],
                }
            )
        return {
            "collection": self.collection_name,
            "metric": self.collection.metadata.get("hnsw:space", "l2"),
            "total_records": self.collection.count(),
            "offset": offset,
            "limit": limit,
            "records": items,
        }

    def delete_document(self, document_id: str) -> int:
        records = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        count = len(records["ids"])
        if count:
            self.collection.delete(where={"document_id": document_id})
        return count
