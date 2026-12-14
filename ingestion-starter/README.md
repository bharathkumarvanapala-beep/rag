# RAG Lab - Document Ingestion Starter

This isolated starter implements only TXT upload, UTF-8 text extraction, and document inspection. It does not include chunking, embeddings, vector storage, retrieval, or LLM generation. The existing full RAG Learning Lab remains unchanged.

## Requirements

- Python and Node.js (the workspace `.venv` and installed Node.js are reused)
- Frontend dependencies installed once with `npm install`

## Start the backend

From the workspace root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir ingestion-starter\backend --reload --host 127.0.0.1 --port 8001
```

- API: `http://127.0.0.1:8001`
- Health: `http://127.0.0.1:8001/api/health`
- Interactive API docs: `http://127.0.0.1:8001/docs`

## Start the React frontend

In a second PowerShell terminal, from the workspace root:

```powershell
Set-Location ingestion-starter\frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. Vite forwards `/api` requests to the FastAPI server on port 8001.

## Upload flow

1. Choose a `.txt` file in **Document Upload**.
2. FastAPI checks the extension, 10 MB size limit, and UTF-8 decoding.
3. The backend saves the original bytes and metadata outside application source code.
4. **Document Inspector** loads the saved metadata and exact decoded text from the API.

Uploaded files and their metadata are stored under `rag-data\ingestion-starter\uploads` by default. Set `RAG_INGESTION_DATA_DIR` to choose another data directory.

## Test

From the workspace root:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'ingestion-starter\backend')
.\.venv\Scripts\python.exe -m pytest ingestion-starter\backend\tests -q
```
