import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class DocumentCatalog:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    file_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    extraction_status TEXT NOT NULL,
                    extracted_text TEXT NOT NULL,
                    extraction_metadata TEXT NOT NULL,
                    pages TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    vector_dimensions INTEGER NOT NULL,
                    pipeline TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS operations (
                    id TEXT PRIMARY KEY,
                    operation_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    document_id TEXT,
                    request TEXT NOT NULL,
                    pipeline TEXT NOT NULL,
                    response TEXT NOT NULL
                )
                """
            )

    def save_document(self, document: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO documents (
                    id, filename, media_type, file_bytes, uploaded_at,
                    extraction_status, extracted_text, extraction_metadata, pages,
                    chunk_size, chunk_overlap, chunk_count, embedding_model,
                    vector_dimensions, pipeline
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document["id"],
                    document["filename"],
                    document["media_type"],
                    document["file_bytes"],
                    document["uploaded_at"],
                    document["extraction_status"],
                    document["extracted_text"],
                    json.dumps(document["extraction_metadata"]),
                    json.dumps(document["pages"]),
                    document["chunk_size"],
                    document["chunk_overlap"],
                    document["chunk_count"],
                    document["embedding_model"],
                    document["vector_dimensions"],
                    json.dumps(document["pipeline"]),
                ),
            )

    def get_document(self, document_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._decode_document(row) if row else None

    def list_documents(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY filename COLLATE NOCASE"
            ).fetchall()
        return [self._decode_document(row, include_text=False) for row in rows]

    def delete_document(self, document_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            connection.execute(
                "DELETE FROM operations WHERE document_id = ?", (document_id,)
            )

    def save_operation(self, operation: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO operations (
                    id, operation_type, created_at, document_id,
                    request, pipeline, response
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    operation["id"],
                    operation["operation_type"],
                    operation["created_at"],
                    operation.get("document_id"),
                    json.dumps(operation["request"]),
                    json.dumps(operation["pipeline"]),
                    json.dumps(operation["response"]),
                ),
            )

    def get_latest_operation(self) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM operations ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "operation_type": row["operation_type"],
            "created_at": row["created_at"],
            "document_id": row["document_id"],
            "request": json.loads(row["request"]),
            "pipeline": json.loads(row["pipeline"]),
            "response": json.loads(row["response"]),
        }

    @staticmethod
    def _decode_document(row, include_text=True) -> dict:
        document = dict(row)
        document["extraction_metadata"] = json.loads(document["extraction_metadata"])
        document["pages"] = json.loads(document["pages"])
        document["pipeline"] = json.loads(document["pipeline"])
        if not include_text:
            document.pop("extracted_text")
        return document
