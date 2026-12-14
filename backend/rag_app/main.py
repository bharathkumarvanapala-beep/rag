import mimetypes
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .catalog import DocumentCatalog
from .config import Settings
from .embeddings import EmbeddingService
from .experiments import ChunkExperimentService
from .extraction import extract_document
from .generation import GenerationUnavailable, OllamaGenerator, create_generator
from .ingestion import DocumentIngestor, IngestionError
from .retrieval import RetrievalService
from .security import SESSION_COOKIE_NAME, SESSION_TTL_SECONDS, AuthManager
from .vector_store import VectorStore


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    limit: int | None = Field(default=None, ge=1, le=20)
    document_id: str | None = None

    @property
    def effective_top_k(self) -> int:
        return self.limit or self.top_k


class ChunkExperimentRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=1, max_length=4000)
    chunk_size: int = Field(default=400, ge=50, le=4000)
    overlap: int = Field(default=60, ge=0, le=3999)
    top_k: int = Field(default=5, ge=1, le=20)


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=512)
    username: str | None = Field(default=None, max_length=128)


PUBLIC_API_PATHS = {
    "/api/health",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/logout",
}
PROTECTED_DOCS_PATHS = {"/docs", "/redoc", "/openapi.json"}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.prepare()
    catalog = DocumentCatalog(settings.catalog_path)
    embedder = EmbeddingService(settings.models_dir)
    store = VectorStore(settings.chroma_dir)
    ingestor = DocumentIngestor(settings, embedder, store, catalog)
    retrieval = RetrievalService(embedder, store, settings)
    experiment_service = ChunkExperimentService(embedder, retrieval, catalog)
    generator = create_generator(settings)
    auth = AuthManager(settings)
    docs_enabled = settings.expose_api_docs or not settings.auth_enabled

    app = FastAPI(
        title="RAG Learning Lab",
        version="2.0.0",
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.store = store
    app.state.auth = auth

    @app.middleware("http")
    async def security_and_auth_middleware(request: Request, call_next):
        path = request.url.path
        requires_auth = auth.enabled and (
            (path.startswith("/api/") and path not in PUBLIC_API_PATHS)
            or (docs_enabled and path in PROTECTED_DOCS_PATHS)
        )
        if requires_auth and not auth.is_authenticated(request):
            response = JSONResponse(
                status_code=401,
                content={"detail": "Authentication required"},
            )
        else:
            response = await call_next(request)

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    def get_document_record(document_id: str) -> dict | None:
        record = catalog.get_document(document_id)
        if record:
            return record
        stored_document = next(
            (item for item in store.list_documents() if item["id"] == document_id),
            None,
        )
        if not stored_document:
            return None
        source_path = next(settings.uploads_dir.glob(f"{document_id}.*"), None)
        if source_path is None:
            return None

        source_bytes = source_path.read_bytes()
        extracted_at = time.perf_counter()
        try:
            extracted = extract_document(stored_document["filename"], source_bytes)
            extraction_status = "reconstructed"
            extraction_metadata = extracted.metadata
            extracted_text = extracted.text
            pages = extracted.pages
            reconstruction_stage = {
                "id": "text_reconstruction",
                "name": "Reconstruct extracted text",
                "purpose": "Re-extract the original file because this record predates saved inspection metadata.",
                "status": "complete",
                "input": {
                    "filename": stored_document["filename"],
                    "file_bytes": len(source_bytes),
                },
                "output": {
                    "extracted_characters": len(extracted_text),
                    "page_count": extraction_metadata["page_count"],
                },
                "duration_ms": round((time.perf_counter() - extracted_at) * 1000, 3),
                "error": None,
            }
        except ValueError as error:
            extraction_status = "failed"
            extraction_metadata = {
                "extension": source_path.suffix.lower(),
                "extraction_method": "legacy reconstruction",
                "page_count": None,
                "error": str(error),
            }
            extracted_text = ""
            pages = []
            reconstruction_stage = {
                "id": "text_reconstruction",
                "name": "Reconstruct extracted text",
                "purpose": "Re-extract the original file because this record predates saved inspection metadata.",
                "status": "failed",
                "input": {
                    "filename": stored_document["filename"],
                    "file_bytes": len(source_bytes),
                },
                "output": {},
                "duration_ms": round((time.perf_counter() - extracted_at) * 1000, 3),
                "error": str(error),
            }
        chunks = store.get_document_chunks(document_id, limit=1)
        first_record = store.get_chunk(chunks[0]["id"]) if chunks else None
        first_metadata = first_record["metadata"] if first_record else {}
        uploaded_at = datetime.fromtimestamp(
            source_path.stat().st_mtime,
            timezone.utc,
        ).isoformat()
        pipeline = [
            {
                "id": "historical_ingestion",
                "name": "Original ingestion history",
                "purpose": "Historical per-stage timings were not recorded for this pre-observation document.",
                "status": "not_recorded",
                "input": {},
                "output": {},
                "duration_ms": 0,
                "error": None,
            },
            reconstruction_stage,
        ]
        record = {
            "id": document_id,
            "filename": stored_document["filename"],
            "media_type": mimetypes.guess_type(stored_document["filename"])[0]
            or "application/octet-stream",
            "file_bytes": len(source_bytes),
            "uploaded_at": uploaded_at,
            "extraction_status": extraction_status,
            "extracted_text": extracted_text,
            "extraction_metadata": extraction_metadata,
            "pages": pages,
            "chunk_size": first_metadata.get("chunk_size") or 0,
            "chunk_overlap": first_metadata.get("chunk_overlap") or 0,
            "chunk_count": stored_document["chunks"],
            "embedding_model": "Not recorded for this legacy document",
            "vector_dimensions": chunks[0]["vector_dimensions"] if chunks else 0,
            "pipeline": pipeline,
        }
        catalog.save_document(record)
        catalog.save_operation(
            {
                "id": uuid.uuid4().hex,
                "operation_type": "legacy document reconstruction",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "document_id": document_id,
                "request": {"filename": record["filename"]},
                "pipeline": pipeline,
                "response": {
                    "extraction_status": extraction_status,
                    "historical_ingestion_recorded": False,
                },
            }
        )
        return catalog.get_document(document_id)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/auth/status")
    def auth_status(request: Request):
        return {
            "auth_enabled": auth.enabled,
            "authenticated": auth.is_authenticated(request),
        }

    @app.post("/api/auth/login")
    def auth_login(payload: LoginRequest, request: Request):
        if not auth.enabled:
            return {"auth_enabled": False, "authenticated": True}
        client_ip = auth.client_key(request)
        retry_after = auth.rate_limiter.retry_after(client_ip)
        if retry_after > 0:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "detail": f"Too many login attempts. Try again in {retry_after} seconds."
                },
            )
        if not auth.verify_credentials(payload.password, username=payload.username):
            auth.rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="Invalid password.")
        auth.rate_limiter.reset(client_ip)
        token = auth.create_session_token()
        response = JSONResponse({"auth_enabled": True, "authenticated": True})
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=auth.is_https_request(request),
            path="/",
        )
        return response

    @app.post("/api/auth/logout")
    def auth_logout():
        response = JSONResponse({"auth_enabled": auth.enabled, "authenticated": False})
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return response

    @app.get("/api/status")
    def get_status():
        llm_status = generator.status()
        ollama_status = (
            llm_status
            if generator.provider_name == "ollama"
            else {"reachable": False, "model_available": False}
        )
        return {
            "ollama": ollama_status,
            "ollama_model": settings.ollama_model,
            "llm": {
                "provider": generator.provider_name,
                "label": generator.provider_label,
                "model": generator.model,
                **llm_status,
            },
            "embedding_model": embedder.model_name,
            "data_dir": "protected server storage" if auth.enabled else str(settings.data_dir),
            "vector_collection": store.collection_name,
            "vector_record_count": store.count(),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "relevance_threshold": settings.max_cosine_distance,
        }

    @app.get("/api/architecture")
    def get_architecture():
        return {
            "embedding_model": embedder.model_name,
            "llm_provider": generator.provider_name,
            "llm_model": generator.model,
            "vector_collection": store.collection_name,
            "vector_metric": store.collection.metadata.get("hnsw:space", "l2"),
            "components": [
                {
                    "id": "browser",
                    "name": "Learning interface",
                    "module": "frontend/index.html, frontend/app.js",
                    "purpose": "Collect uploads and questions; display backend stage traces and source records.",
                    "receives": "Files, questions, and experiment settings from the user.",
                    "produces": "HTTP requests to the local FastAPI endpoints.",
                },
                {
                    "id": "api",
                    "name": "FastAPI",
                    "module": "backend/rag_app/main.py",
                    "purpose": "Validate requests, coordinate services, and return actual processing traces.",
                    "receives": "Multipart document uploads and JSON queries or experiments.",
                    "produces": "Stage inputs, outputs, timings, errors, and source references.",
                },
                {
                    "id": "extraction",
                    "name": "Text extraction",
                    "module": "backend/rag_app/extraction.py",
                    "purpose": "Extract selectable PDF text or decode UTF-8 TXT/Markdown.",
                    "receives": "Original file bytes and filename.",
                    "produces": "Extracted text, page offsets, extraction method, and status.",
                },
                {
                    "id": "source_files",
                    "name": "Original file store",
                    "module": str(settings.uploads_dir),
                    "purpose": "Persist the uploaded original outside application source code.",
                    "receives": "Validated source file bytes.",
                    "produces": "A local file referenced by its document ID.",
                },
                {
                    "id": "chunking",
                    "name": "Chunking",
                    "module": "backend/rag_app/chunking.py",
                    "purpose": "Split extracted text into overlapping passages with character offsets.",
                    "receives": "Extracted text and chunk-size/overlap settings.",
                    "produces": "Passages with word counts, offsets, and source page references.",
                },
                {
                    "id": "embedding",
                    "name": "Embedding model",
                    "module": f"backend/rag_app/embeddings.py · {settings.models_dir}",
                    "purpose": "Map passages and questions to numeric vectors.",
                    "receives": "Chunk text or a search question.",
                    "produces": "Vectors whose dimensions and previews come from the loaded model.",
                },
                {
                    "id": "catalog",
                    "name": "Document and operation catalog",
                    "module": str(settings.catalog_path),
                    "purpose": "Persist extracted text, document metadata, and operation traces.",
                    "receives": "Document inspection metadata and pipeline inputs/outputs.",
                    "produces": "Document Inspector and Pipeline Monitor records.",
                },
                {
                    "id": "vector_database",
                    "name": "ChromaDB",
                    "module": f"backend/rag_app/vector_store.py · {settings.chroma_dir}",
                    "purpose": "Persist vectors with text, IDs, and retrieval metadata.",
                    "receives": "Embedding vectors and source/chunk metadata.",
                    "produces": "Persistent records and ranked nearest-neighbor results.",
                },
                {
                    "id": "retrieval",
                    "name": "Retrieval",
                    "module": "backend/rag_app/retrieval.py",
                    "purpose": "Embed a question and request the configured Top-K nearest records.",
                    "receives": "Question, Top-K, and optional document filter.",
                    "produces": "Ranked source chunks and raw cosine distances.",
                },
                {
                    "id": "generation",
                    "name": f"{generator.provider_label} generation",
                    "module": "backend/rag_app/generation.py",
                    "purpose": f"Send the question and relevant passages to {generator.provider_label} ({generator.model}).",
                    "receives": "The exact prompt and request payload shown in the LLM Inspector.",
                    "produces": "Generated answer, model name, request status, and elapsed time.",
                },
            ],
            "connections": [
                {"from": "browser", "to": "api", "transport": "HTTP on the local app origin"},
                {"from": "api", "to": "extraction", "transport": "in-process Python call"},
                {"from": "api", "to": "source_files", "transport": "original file bytes"},
                {"from": "api", "to": "catalog", "transport": "SQLite document metadata and traces"},
                {"from": "extraction", "to": "chunking", "transport": "extracted text"},
                {"from": "chunking", "to": "embedding", "transport": "chunk text"},
                {"from": "embedding", "to": "vector_database", "transport": "numeric vectors"},
                {"from": "api", "to": "retrieval", "transport": "question and Top-K"},
                {"from": "retrieval", "to": "embedding", "transport": "query text"},
                {"from": "retrieval", "to": "vector_database", "transport": "query vector"},
                {"from": "retrieval", "to": "generation", "transport": "question and relevant source chunks"},
                {"from": "generation", "to": "api", "transport": "in-process answer and model metadata"},
                {"from": "api", "to": "browser", "transport": "JSON response with stage traces and sources"},
                {"from": "catalog", "to": "api", "transport": "SQLite inspection records and operation history"},
            ],
        }

    @app.get("/api/documents")
    def list_documents():
        catalog_documents = {
            item["id"]: item for item in catalog.list_documents()
        }
        summary_fields = (
            "file_bytes",
            "uploaded_at",
            "extraction_status",
            "chunk_size",
            "chunk_overlap",
            "chunk_count",
            "embedding_model",
            "vector_dimensions",
        )
        documents = []
        for item in store.list_documents():
            catalog_record = catalog_documents.get(item["id"], {})
            documents.append(
                {
                    **item,
                    **{
                        key: catalog_record[key]
                        for key in summary_fields
                        if key in catalog_record
                    },
                }
            )
        return {"documents": documents}

    @app.post("/api/documents", status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        chunk_size: int | None = Form(default=None),
        overlap: int | None = Form(default=None),
    ):
        content = await file.read(settings.max_upload_bytes + 1)
        try:
            return ingestor.ingest(
                file.filename or "",
                content,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        except IngestionError as error:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(error),
                    "pipeline": error.pipeline,
                },
            )

    @app.get("/api/sample-document")
    def sample_document():
        sample_path = Path(__file__).resolve().parents[1] / "samples" / "rag_learning_guide.txt"
        return FileResponse(
            sample_path,
            media_type="text/plain",
            filename=sample_path.name,
        )

    @app.post("/api/documents/sample", status_code=201)
    def upload_sample_document(
        chunk_size: int | None = Query(default=None, ge=50, le=4000),
        overlap: int | None = Query(default=None, ge=0, le=3999),
    ):
        sample_path = Path(__file__).resolve().parents[1] / "samples" / "rag_learning_guide.txt"
        try:
            return ingestor.ingest(
                sample_path.name,
                sample_path.read_bytes(),
                chunk_size=chunk_size,
                overlap=overlap,
            )
        except IngestionError as error:
            return JSONResponse(
                status_code=400,
                content={"detail": str(error), "pipeline": error.pipeline},
            )

    @app.get("/api/documents/{document_id}/inspection")
    def inspect_document(
        document_id: str,
        text_offset: int = Query(default=0, ge=0),
        text_limit: int = Query(default=20000, ge=1, le=100000),
    ):
        document = get_document_record(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        extracted_text = document.pop("extracted_text")
        text_end = min(text_offset + text_limit, len(extracted_text))
        document["extracted_characters"] = len(extracted_text)
        return {
            "document": document,
            "extracted_text": extracted_text[text_offset:text_end],
            "text_offset": text_offset,
            "text_limit": text_limit,
            "has_more_text": text_end < len(extracted_text),
            "embedding_model": document["embedding_model"],
            "vector_dimensions": document["vector_dimensions"],
        }

    @app.get("/api/documents/{document_id}/chunks")
    def get_document_chunks(
        document_id: str,
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        include_vectors: bool = False,
    ):
        document = get_document_record(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        embedding_stage = next(
            (stage for stage in document["pipeline"] if stage["id"] == "embedding"),
            {},
        )
        return {
            "document": {
                "id": document["id"],
                "filename": document["filename"],
                "chunks": document["chunk_count"],
            },
            "chunks": store.get_document_chunks(
                document_id,
                include_vectors=include_vectors,
                limit=limit,
                offset=offset,
            ),
            "total": document["chunk_count"],
            "offset": offset,
            "limit": limit,
            "embedding_model": document["embedding_model"],
            "vector_dimensions": document["vector_dimensions"],
            "embedding_time_ms": embedding_stage.get("duration_ms", 0),
        }

    @app.get("/api/documents/{document_id}/file")
    def get_original_file(document_id: str):
        document = get_document_record(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        source_path = next(settings.uploads_dir.glob(f"{document_id}.*"), None)
        if source_path is None:
            raise HTTPException(status_code=404, detail="Original document file not found")
        return FileResponse(
            source_path,
            media_type=document["media_type"],
            filename=document["filename"],
        )

    @app.get("/api/documents/{document_id}/chunks/{chunk_id}/vector")
    def get_chunk_vector(document_id: str, chunk_id: str):
        document = get_document_record(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        chunk = store.get_chunk(chunk_id)
        if not chunk or chunk["metadata"]["document_id"] != document_id:
            raise HTTPException(status_code=404, detail="Chunk not found")
        vector = store.get_vector(chunk_id)
        if vector is None:
            raise HTTPException(status_code=404, detail="Vector not found")
        return {
            "document_id": document_id,
            "chunk_id": chunk_id,
            "model": document["embedding_model"],
            "dimensions": len(vector),
            "vector": vector,
        }

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        deleted = ingestor.delete(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted_chunks": deleted}

    @app.get("/api/vector-store")
    def inspect_vector_store(
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ):
        result = store.explore_records(limit=limit, offset=offset)
        result["storage_path"] = str(settings.chroma_dir)
        result["embedding_model"] = embedder.model_name
        return result

    @app.get("/api/operations/latest")
    def latest_operation():
        return {"operation": catalog.get_latest_operation()}

    @app.post("/api/query")
    def query_documents(request: QueryRequest):
        operation_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        top_k = request.effective_top_k
        retrieval_start = time.perf_counter()
        try:
            result = retrieval.retrieve(
                request.question,
                limit=top_k,
                document_id=request.document_id,
            )
        except Exception as error:
            pipeline = [
                {
                    "id": "retrieval",
                    "name": "Embed question and retrieve chunks",
                    "purpose": "Find source passages matching the query.",
                    "status": "failed",
                    "input": {
                        "query": request.question,
                        "top_k": top_k,
                        "document_id": request.document_id,
                    },
                    "output": {},
                    "duration_ms": round(
                        (time.perf_counter() - retrieval_start) * 1000, 3
                    ),
                    "error": str(error),
                }
            ]
            catalog.save_operation(
                {
                    "id": operation_id,
                    "operation_type": "query",
                    "created_at": created_at,
                    "document_id": request.document_id,
                    "request": request.model_dump(),
                    "pipeline": pipeline,
                    "response": {"status": "failed", "error": str(error)},
                }
            )
            return JSONResponse(
                status_code=400 if isinstance(error, ValueError) else 500,
                content={"detail": str(error), "pipeline": pipeline},
            )

        relevant = result["relevant_matches"]
        sources = [
            {
                "id": match["metadata"].get("chunk_id", match.get("id")),
                "document_id": match["metadata"]["document_id"],
                "filename": match["metadata"]["filename"],
                "chunk_index": match["metadata"]["chunk_index"],
                "text": match["text"],
                "start_char": match["metadata"].get("start_char"),
                "end_char": match["metadata"].get("end_char"),
                "page_numbers": (
                    [
                        int(page)
                        for page in match["metadata"].get("page_numbers", "").split(",")
                        if page
                    ]
                    if "page_numbers" in match["metadata"]
                    else None
                ),
                "rank": match["rank"],
                "distance": match["distance"],
                "relevant": match["relevant"],
            }
            for match in result["matches"]
        ]
        pipeline = [
            {
                "id": "query_embedding",
                "name": "Embed the question",
                "purpose": "Map the user's question into the same vector space as stored chunks.",
                "status": "complete" if result["query_embedding"] else "skipped",
                "input": {
                    "query": request.question,
                    "model": result["embedding_model"],
                },
                "output": {
                    "dimensions": result["query_vector_dimensions"],
                    "vector_preview": result["query_vector_preview"],
                },
                "duration_ms": result["embedding_time_ms"],
                "error": None,
            },
            {
                "id": "retrieval",
                "name": "Retrieve Top-K chunks",
                "purpose": "Search the persistent ChromaDB collection using cosine distance.",
                "status": "complete",
                "input": {
                    "top_k": top_k,
                    "document_id": request.document_id,
                    "metric": result["metric"],
                },
                "output": {
                    "returned": len(sources),
                    "relevant": len(relevant),
                    "ranked_chunk_ids": [source["id"] for source in sources],
                    "threshold": result["relevance_threshold"],
                },
                "duration_ms": result["retrieval_time_ms"],
                "error": None,
            },
        ]

        llm_inspector = {
            "status": "skipped",
            "provider": generator.provider_name,
            "provider_label": generator.provider_label,
            "model": generator.model,
            "system_prompt": None,
            "context": "",
            "full_prompt": None,
            "request_payload": None,
            "request_sent": False,
            "response": None,
            "duration_ms": 0,
            "error": None,
        }
        if not relevant:
            answer = "I couldn't find relevant information in the indexed documents."
            generation_status = "not_enough_relevant_context"
            pipeline.append(
                {
                    "id": "generation",
                    "name": "Generate an answer",
                    "purpose": f"Ask {generator.provider_label} to answer from relevant passages.",
                    "status": "skipped",
                    "input": {"relevant_chunk_count": 0},
                    "output": {"reason": "No passages met the relevance threshold."},
                    "duration_ms": 0,
                    "error": None,
                }
            )
        else:
            prepared = generator.prepare(request.question, relevant)
            llm_inspector.update(
                {
                    "status": "prepared",
                    "system_prompt": prepared.system_prompt,
                    "context": prepared.context,
                    "full_prompt": prepared.full_prompt,
                    "request_payload": prepared.request_payload,
                }
            )
            generation_start = time.perf_counter()
            try:
                generated = generator.generate(prepared)
                answer = generated.answer
                generation_status = "generated"
                llm_inspector.update(
                    {
                        "status": "complete",
                        "request_sent": True,
                        "response": generated.answer,
                        "duration_ms": generated.duration_ms,
                    }
                )
                generation_error = None
            except GenerationUnavailable as error:
                answer = (
                    "Relevant passages were retrieved, but answer generation is "
                    f"unavailable. {error}"
                )
                generation_status = "unavailable"
                generation_error = str(error)
                llm_inspector.update(
                    {
                        "status": "unavailable",
                        "request_sent": error.request_sent,
                        "duration_ms": round(
                            (time.perf_counter() - generation_start) * 1000, 3
                        ),
                        "error": str(error),
                    }
                )
            except Exception as error:
                answer = f"Answer generation failed: {error}"
                generation_status = "error"
                generation_error = str(error)
                llm_inspector.update(
                    {
                        "status": "failed",
                        "request_sent": None,
                        "duration_ms": round(
                            (time.perf_counter() - generation_start) * 1000, 3
                        ),
                        "error": str(error),
                    }
                )
            pipeline.append(
                {
                    "id": "generation",
                    "name": "Generate an answer",
                    "purpose": f"Send the prepared prompt and retrieved sources to {generator.provider_label}.",
                    "status": llm_inspector["status"],
                    "input": {
                        "model": llm_inspector["model"],
                        "system_prompt": llm_inspector["system_prompt"],
                        "context": llm_inspector["context"],
                        "full_prompt": llm_inspector["full_prompt"],
                        "request_payload": llm_inspector["request_payload"],
                    },
                    "output": {"response": llm_inspector["response"]},
                    "duration_ms": llm_inspector["duration_ms"],
                    "error": generation_error,
                }
            )

        pipeline.insert(
            0,
            {
                "id": "question",
                "name": "Receive question",
                "purpose": "Capture the original user input and retrieval settings.",
                "status": "complete",
                "input": {
                    "question": request.question,
                    "top_k": top_k,
                    "document_id": request.document_id,
                },
                "output": {"accepted": True},
                "duration_ms": 0,
                "error": None,
            },
        )
        response = {
            "operation_id": operation_id,
            "created_at": created_at,
            "question": request.question,
            "answer": answer,
            "generation_status": generation_status,
            "llm_provider": generator.provider_name,
            "model": generator.model if generation_status == "generated" else None,
            "metric": result["metric"],
            "top_k": top_k,
            "query_embedding": result["query_embedding"],
            "query_vector_dimensions": result["query_vector_dimensions"],
            "query_vector_preview": result["query_vector_preview"],
            "embedding_model": result["embedding_model"],
            "embedding_time_ms": result["embedding_time_ms"],
            "retrieval_time_ms": result["retrieval_time_ms"],
            "relevance_threshold": result["relevance_threshold"],
            "sources": sources,
            "llm_inspector": llm_inspector,
            "pipeline": pipeline,
        }
        catalog.save_operation(
            {
                "id": operation_id,
                "operation_type": "query",
                "created_at": created_at,
                "document_id": request.document_id,
                "request": request.model_dump(),
                "pipeline": pipeline,
                "response": response,
            }
        )
        return response

    @app.post("/api/experiments/chunks")
    def compare_chunks(request: ChunkExperimentRequest):
        try:
            result = experiment_service.compare(
                document_id=request.document_id,
                query=request.question,
                chunk_size=request.chunk_size,
                overlap=request.overlap,
                top_k=request.top_k,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        operation_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        result["operation_id"] = operation_id
        result["created_at"] = created_at
        catalog.save_operation(
            {
                "id": operation_id,
                "operation_type": "chunk_experiment",
                "created_at": created_at,
                "document_id": request.document_id,
                "request": request.model_dump(),
                "pipeline": result["pipeline"],
                "response": result,
            }
        )
        return result

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    def index():
        return FileResponse(frontend_dir / "index.html")

    return app


app = create_app()
