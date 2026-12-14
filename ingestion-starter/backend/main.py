import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2].parent / "rag-data" / "ingestion-starter"


def create_app(data_dir: Path | None = None) -> FastAPI:
    data_dir = Path(
        data_dir
        or os.environ.get("RAG_INGESTION_DATA_DIR", str(DEFAULT_DATA_DIR))
    )
    uploads_dir = data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="RAG Lab - Document Ingestion", version="0.1.0")
    app.state.uploads_dir = uploads_dir

    def load_document(document_id: str) -> tuple[dict, str]:
        try:
            normalized_id = uuid.UUID(document_id).hex
        except ValueError as error:
            raise HTTPException(status_code=404, detail="Document not found.") from error

        metadata_path = uploads_dir / f"{normalized_id}.json"
        text_path = uploads_dir / f"{normalized_id}.txt"
        if not metadata_path.is_file() or not text_path.is_file():
            raise HTTPException(status_code=404, detail="Document not found.")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        try:
            extracted_text = text_path.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=500,
                detail="The saved TXT file could not be decoded as UTF-8.",
            ) from error
        return metadata, extracted_text

    @app.get("/api/health")
    def health():
        return {"status": "ok", "feature": "TXT upload and inspection"}

    @app.get("/api/documents")
    def list_documents():
        documents = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in uploads_dir.glob("*.json")
        ]
        documents.sort(key=lambda item: item["uploaded_at"], reverse=True)
        return {"documents": documents}

    @app.post("/api/documents", status_code=201)
    async def upload_document(file: UploadFile = File(...)):
        original_filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        if not original_filename:
            raise HTTPException(status_code=400, detail="Choose a TXT file to upload.")
        if Path(original_filename).suffix.lower() != ".txt":
            raise HTTPException(
                status_code=415,
                detail="Only .txt files are supported in this ingestion step.",
            )

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="The TXT file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The TXT file exceeds the 10 MB upload limit.",
            )
        try:
            extracted_text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=400,
                detail="The file is not valid UTF-8 text. Save it as UTF-8 and retry.",
            ) from error

        document_id = uuid.uuid4().hex
        metadata = {
            "id": document_id,
            "filename": original_filename,
            "content_type": file.content_type or "text/plain",
            "file_bytes": len(content),
            "encoding": "UTF-8",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "extraction_status": "complete",
            "extracted_characters": len(extracted_text),
        }
        text_path = uploads_dir / f"{document_id}.txt"
        metadata_path = uploads_dir / f"{document_id}.json"
        try:
            text_path.write_bytes(content)
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            if text_path.exists():
                text_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail="The uploaded document could not be saved.",
            ) from error

        return {"document": metadata, "extracted_text": extracted_text}

    @app.get("/api/documents/{document_id}")
    def inspect_document(document_id: str):
        metadata, extracted_text = load_document(document_id)
        return {"document": metadata, "extracted_text": extracted_text}

    return app


app = create_app()
