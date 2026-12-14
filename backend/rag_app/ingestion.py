import mimetypes
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .catalog import DocumentCatalog
from .chunking import split_text_detailed
from .extraction import extract_document


class IngestionError(ValueError):
    def __init__(self, message: str, pipeline: list[dict]):
        super().__init__(message)
        self.pipeline = pipeline


class DocumentIngestor:
    def __init__(self, settings, embedder, store, catalog=None):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.catalog = catalog or DocumentCatalog(settings.catalog_path)

    def ingest(
        self,
        filename: str,
        content: bytes,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> dict:
        pipeline = []
        document_id = uuid.uuid4().hex
        safe_filename = Path(filename).name
        chunk_size = chunk_size if chunk_size is not None else self.settings.chunk_size
        overlap = overlap if overlap is not None else self.settings.chunk_overlap

        validation_start = time.perf_counter()
        try:
            if not content:
                raise ValueError("The uploaded file is empty")
            if len(content) > self.settings.max_upload_bytes:
                raise ValueError("File exceeds the 25 MB upload limit")
            if chunk_size < 50 or chunk_size > 4000:
                raise ValueError("Chunk size must be between 50 and 4000 characters")
            if overlap < 0 or overlap >= chunk_size:
                raise ValueError("Overlap must be smaller than chunk size")
        except ValueError as error:
            pipeline.append(
                self._stage(
                    "validation",
                    "Validate upload",
                    "Reject unsupported or invalid inputs before processing.",
                    "failed",
                    {"filename": safe_filename, "file_bytes": len(content)},
                    {},
                    time.perf_counter() - validation_start,
                    str(error),
                )
            )
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error

        source_path = self.settings.uploads_dir / (
            f"{document_id}{Path(safe_filename).suffix.lower()}"
        )
        try:
            source_path.write_bytes(content)
        except OSError as error:
            pipeline.append(
                self._stage(
                    "upload",
                    "Save original file",
                    "Keep the original file outside application source code.",
                    "failed",
                    {"filename": safe_filename, "file_bytes": len(content)},
                    {},
                    time.perf_counter() - validation_start,
                    str(error),
                )
            )
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error
        pipeline.append(
            self._stage(
                "upload",
                "Save original file",
                "Keep the original file outside application source code.",
                "complete",
                {"filename": safe_filename, "file_bytes": len(content)},
                {"document_id": document_id, "stored_path": str(source_path)},
                time.perf_counter() - validation_start,
            )
        )

        extraction_start = time.perf_counter()
        try:
            extracted = extract_document(safe_filename, content)
        except ValueError as error:
            pipeline.append(
                self._stage(
                    "extraction",
                    "Extract text",
                    "Read selectable text from the PDF or decode UTF-8 text files.",
                    "failed",
                    {"document_id": document_id, "filename": safe_filename},
                    {},
                    time.perf_counter() - extraction_start,
                    str(error),
                )
            )
            source_path.unlink(missing_ok=True)
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error
        pipeline.append(
            self._stage(
                "extraction",
                "Extract text",
                "Read selectable text from the PDF or decode UTF-8 text files.",
                "complete",
                {"document_id": document_id, "filename": safe_filename},
                {
                    "characters": len(extracted.text),
                    "page_count": extracted.metadata["page_count"],
                    "method": extracted.metadata["extraction_method"],
                },
                time.perf_counter() - extraction_start,
            )
        )

        chunk_start = time.perf_counter()
        try:
            chunks = split_text_detailed(
                extracted.text,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            if not chunks:
                raise ValueError("No text chunks could be created from the document")
            for chunk in chunks:
                chunk["chunk_size"] = chunk_size
                chunk["chunk_overlap"] = overlap
                chunk["page_numbers"] = [
                    page["page_number"]
                    for page in extracted.pages
                    if chunk["start_char"] < page["end_char"]
                    and chunk["end_char"] > page["start_char"]
                ]
        except ValueError as error:
            pipeline.append(
                self._stage(
                    "chunking",
                    "Split into chunks",
                    "Split extracted text into overlapping passages for indexing.",
                    "failed",
                    {"characters": len(extracted.text), "chunk_size": chunk_size},
                    {},
                    time.perf_counter() - chunk_start,
                    str(error),
                )
            )
            source_path.unlink(missing_ok=True)
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error
        pipeline.append(
            self._stage(
                "chunking",
                "Split into chunks",
                "Split extracted text into overlapping passages for indexing.",
                "complete",
                {
                    "characters": len(extracted.text),
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                },
                {
                    "chunk_count": len(chunks),
                    "chunks": [
                        {
                            "index": index,
                            "start_char": chunk["start_char"],
                            "end_char": chunk["end_char"],
                            "characters": chunk["character_count"],
                            "words": chunk["word_count"],
                            "overlap_chars": chunk["overlap_chars"],
                        }
                        for index, chunk in enumerate(chunks)
                    ],
                },
                time.perf_counter() - chunk_start,
            )
        )

        embedding_start = time.perf_counter()
        try:
            embeddings = self.embedder.embed_documents(
                [chunk["text"] for chunk in chunks]
            )
            if len(embeddings) != len(chunks):
                raise ValueError("The embedding model returned an unexpected vector count")
            vector_dimensions = len(embeddings[0])
        except Exception as error:
            pipeline.append(
                self._stage(
                    "embedding",
                    "Create embeddings",
                    "Convert each chunk into a numeric vector using the local embedding model.",
                    "failed",
                    {"chunk_count": len(chunks), "model": self.embedder.model_name},
                    {},
                    time.perf_counter() - embedding_start,
                    str(error),
                )
            )
            source_path.unlink(missing_ok=True)
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error
        pipeline.append(
            self._stage(
                "embedding",
                "Create embeddings",
                "Convert each chunk into a numeric vector using the local embedding model.",
                "complete",
                {"chunk_count": len(chunks), "model": self.embedder.model_name},
                {
                    "vector_count": len(embeddings),
                    "dimensions": vector_dimensions,
                    "first_vector_preview": embeddings[0][:12],
                },
                time.perf_counter() - embedding_start,
            )
        )

        storage_start = time.perf_counter()
        try:
            chunk_ids = self.store.add_chunks(
                document_id,
                safe_filename,
                chunks,
                embeddings,
            )
            storage_output = {
                "collection": self.store.collection_name,
                "record_count": len(chunk_ids),
                "chunk_ids": chunk_ids,
            }
            pipeline.append(
                self._stage(
                    "storage",
                    "Store vectors and source chunks",
                    "Persist chunk text, vectors, IDs, and retrieval metadata in ChromaDB.",
                    "complete",
                    {"document_id": document_id, "collection": self.store.collection_name},
                    storage_output,
                    time.perf_counter() - storage_start,
                )
            )
        except Exception as error:
            self.store.delete_document(document_id)
            source_path.unlink(missing_ok=True)
            pipeline.append(
                self._stage(
                    "storage",
                    "Store vectors and source chunks",
                    "Persist chunk text, vectors, IDs, and retrieval metadata in ChromaDB.",
                    "failed",
                    {"document_id": document_id, "collection": self.store.collection_name},
                    {},
                    time.perf_counter() - storage_start,
                    str(error),
                )
            )
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error

        uploaded_at = datetime.now(timezone.utc).isoformat()
        media_type = mimetypes.guess_type(safe_filename)[0] or "application/octet-stream"
        document_record = {
            "id": document_id,
            "filename": safe_filename,
            "media_type": media_type,
            "file_bytes": len(content),
            "uploaded_at": uploaded_at,
            "extraction_status": "complete",
            "extracted_text": extracted.text,
            "extraction_metadata": extracted.metadata,
            "pages": extracted.pages,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "chunk_count": len(chunks),
            "embedding_model": self.embedder.model_name,
            "vector_dimensions": vector_dimensions,
            "pipeline": pipeline,
        }
        catalog_start = time.perf_counter()
        catalog_stage = self._stage(
            "catalog",
            "Save document inspection metadata",
            "Persist extracted text, document metadata, and the ingestion trace in SQLite.",
            "complete",
            {"document_id": document_id, "catalog_path": str(self.settings.catalog_path)},
            {"extracted_characters": len(extracted.text), "chunk_count": len(chunks)},
            0,
        )
        pipeline.append(catalog_stage)
        try:
            self.catalog.save_document(document_record)
            catalog_stage["duration_ms"] = round(
                (time.perf_counter() - catalog_start) * 1000, 3
            )
            document_record["pipeline"] = pipeline
            self.catalog.save_document(document_record)
        except Exception as error:
            catalog_stage.update(
                {
                    "status": "failed",
                    "output": {},
                    "duration_ms": round(
                        (time.perf_counter() - catalog_start) * 1000, 3
                    ),
                    "error": str(error),
                }
            )
            self.store.delete_document(document_id)
            source_path.unlink(missing_ok=True)
            self.catalog.delete_document(document_id)
            self._save_failed_operation(document_id, safe_filename, pipeline, error)
            raise IngestionError(str(error), pipeline) from error

        operation_id = uuid.uuid4().hex
        response = {
            "operation_id": operation_id,
            "created_at": uploaded_at,
            "id": document_id,
            "filename": safe_filename,
            "chunks": len(chunks),
            "characters": len(extracted.text),
            "vector_dimensions": vector_dimensions,
            "embedding_model": self.embedder.model_name,
            "pipeline": pipeline,
        }
        self.catalog.save_operation(
            {
                "id": operation_id,
                "operation_type": "ingestion",
                "created_at": uploaded_at,
                "document_id": document_id,
                "request": {
                    "filename": safe_filename,
                    "file_bytes": len(content),
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                },
                "pipeline": pipeline,
                "response": response,
            }
        )
        return response

    def delete(self, document_id: str) -> int:
        chunks_deleted = self.store.delete_document(document_id)
        if chunks_deleted:
            for path in self.settings.uploads_dir.glob(f"{document_id}.*"):
                path.unlink(missing_ok=True)
            self.catalog.delete_document(document_id)
        return chunks_deleted

    def _save_failed_operation(
        self,
        document_id: str,
        filename: str,
        pipeline: list[dict],
        error: Exception,
    ):
        self.catalog.save_operation(
            {
                "id": uuid.uuid4().hex,
                "operation_type": "ingestion",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "document_id": document_id,
                "request": {"filename": filename},
                "pipeline": pipeline,
                "response": {"status": "failed", "error": str(error)},
            }
        )

    @staticmethod
    def _stage(
        stage_id: str,
        name: str,
        purpose: str,
        status: str,
        input_data: dict,
        output_data: dict,
        duration_seconds: float,
        error: str | None = None,
    ) -> dict:
        return {
            "id": stage_id,
            "name": name,
            "purpose": purpose,
            "status": status,
            "input": input_data,
            "output": output_data,
            "duration_ms": round(duration_seconds * 1000, 3),
            "error": error,
        }
