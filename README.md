# RAG Learning Lab

A local, inspectable retrieval-augmented generation (RAG) learning app. Explore each real backend operation from file extraction through Ollama prompting, including inputs, outputs, IDs, timings, errors, and source references.

## Minimal ingestion starter

For the first learning step only, an isolated [React + FastAPI TXT ingestion starter](ingestion-starter/README.md) is available. It supports upload, UTF-8 text extraction, and document inspection without running chunking, embeddings, vector storage, or generation. It uses ports 5173 and 8001; the full Observation Studio below remains unchanged on port 8000.

## Requirements

- Python 3.10 or later
- Ollama is optional. Without it, document ingestion, embeddings, vector search, source inspection, and deletion still work. The embedding model is downloaded on first use, so that first run needs internet access.

## Install

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

If PowerShell prevents activation, you can skip activation and use `.venv\Scripts\python.exe` for the commands below.

The first document upload downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding model into the data directory. It is separate from application code.

### Optional: enable generated answers with Ollama

1. Install Ollama from [ollama.com/download/windows](https://ollama.com/download/windows) and start it.
2. In PowerShell, download the configured model:

   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Check that it is available with `ollama list`.

The app connects to Ollama at `http://localhost:11434`. Set `OLLAMA_URL` or `OLLAMA_MODEL` to use a different local endpoint or model. The Ollama model files are managed by Ollama, outside this project.

### Optional: enable generated answers with Google Gemini (for cloud hosting)

Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, defaulting to `gemini-2.5-flash`). When `GEMINI_API_KEY` is set and `LLM_PROVIDER` is `auto` (default) or `gemini`, the backend uses the Google Gemini REST API instead of local Ollama.

## Deploy to Render or Railway from GitHub

1. Push this repository to GitHub (the `.gitignore` excludes `.venv`, `node_modules`, `.env`, and `rag-data/`).
2. Connect the GitHub repository in **Render** (uses `render.yaml` + `Dockerfile`) or **Railway** (uses `railway.toml` + `Dockerfile`).
3. Set the environment variables on the host:
   - `GEMINI_API_KEY`: your Google AI Studio Gemini API key
   - `GEMINI_MODEL`: `gemini-2.5-flash` (optional override)
   - `LLM_PROVIDER`: `gemini` (or `auto`)
   - `APP_PASSWORD`: strong password to lock the website, `/api/*` endpoints, and `/docs` behind a sign-in screen
   - `APP_SESSION_SECRET`: random secret used to sign `HttpOnly` session cookies (`render.yaml` auto-generates this on Render)
   - `RAG_DATA_DIR`: `/data`
4. Mount a **persistent volume/disk** at `/data` so uploaded files, the cached FastEmbed model, `catalog.sqlite3`, and `chroma/` survive restarts/redeploys. At least 1–2 GB of RAM is recommended for FastEmbed + ChromaDB.

## Start

From the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn rag_app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Do not use a static-file server such as VS Code Live Server on port 5500; this app serves both its interface and API through FastAPI on port 8000. The API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

- **RAG Learning Lab:** `http://127.0.0.1:8000` (FastAPI serves the browser UI and API)
- **Ollama:** `http://localhost:11434` (optional local model service)

To run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

## Architecture

Application source code lives in `backend\`, `frontend\`, and this README. Runtime files live in the sibling `rag-data\` directory by default:

```text
rag\
  backend\rag_app\       API and RAG pipeline modules
  backend\tests\         Focused pipeline tests
  frontend\              Local browser interface
  .venv\                 Python dependencies
rag-data\
  uploads\               Original uploaded files
  models\                Downloaded FastEmbed embedding model
  chroma\                Persistent ChromaDB collection and vectors
  catalog.sqlite3        Extracted text, document metadata, and operation traces
```

Override the data location with `RAG_DATA_DIR`. The embedding model, uploaded documents, and ChromaDB files do not live alongside application source. Ollama stores its own model files in Ollama's configured model directory.

### Pipeline walkthrough

1. **Upload and extract** — `ingestion.py` validates the file, `extraction.py` extracts PDF/TXT/Markdown text, and the original file is saved under `rag-data\uploads`.
2. **Chunk** — `chunking.py` normalizes whitespace and splits text into chunks of up to 800 characters with 120 characters of overlap by default. Per-document chunk size and overlap can be changed at upload. Chunk records retain extracted-text character offsets, word/character counts, overlap size, page references, and stable chunk IDs.
3. **Embed** — `embeddings.py` uses the local `all-MiniLM-L6-v2` model through FastEmbed. It creates a vector for each chunk and for each search query. This is separate from the answer-generating LLM; Ollama is not needed to embed.
4. **Store** — `vector_store.py` stores chunk text, document/chunk metadata, and vectors in a persistent ChromaDB collection using cosine distance.
5. **Catalog** — `catalog.py` saves extracted text, document metadata, and the stage trace in SQLite, separately from ChromaDB's searchable vectors.
6. **Retrieve** — `retrieval.py` embeds a question and asks ChromaDB for the closest chunks. The Retrieval Explorer shows the raw cosine distance: **lower is closer**, and it is not a confidence percentage. The default relevance cutoff is a cosine distance of `0.75`; this is a retrieval filter, not an answer-confidence score.
7. **Generate and cite** — `generation.py` sends only relevant passages to the optional Ollama model and asks it to cite the source labels, including document and chunk IDs. The API also returns those source passages for inspection. When no relevant passages are found, the app clearly says it could not find relevant information instead of asking the LLM to guess. If Ollama is unavailable, the retrieved passages remain visible and the app explains why it could not generate an answer.

## Observation Studio

The browser UI includes interactive Architecture, Document, Chunk, Embedding, Vector Database, Retrieval, LLM, Pipeline Monitor, and Experiments explorers. These views query the backend; model names, dimensions, vectors, rankings, timings, prompts, and responses are not fabricated for display.

- **Architecture Explorer** — shows the implemented modules, their inputs/outputs, and the actual communication paths.
- **Document Inspector** — displays extraction status, metadata, source file, and paginated extracted text.
- **Chunk Explorer** — shows text, chunk ID, character offsets, word count, overlap, and PDF page references.
- **Embedding Explorer** — previews vectors read from ChromaDB and can load a selected chunk's full vector.
- **Vector Database Explorer** — pages through stored collection records, IDs, metadata, source text, and vector previews.
- **Retrieval Explorer** — shows the submitted question, its vector preview, requested Top-K, ranking, raw cosine distances, and retrieved source IDs.
- **LLM Inspector** — shows the configured model, system prompt, retrieved context, complete prompt and exact request payload. It indicates whether the request was actually sent; when Ollama is unavailable, the prepared request is clearly marked as unsent.
- **Pipeline Monitor** — persists the most recent operation and lets you expand each stage to inspect inputs, outputs, purpose, duration, and errors.
- **Experiments** — add the included `rag_learning_guide.txt`, then compare chunk size, overlap, and Top-K. Preview chunks are embedded and ranked by the real local embedding model, but are explicitly marked in-memory and do not alter ChromaDB.

The upload controls also let you set chunk size and overlap for documents that will actually be indexed. The playground lets you change Top-K. Distances are raw cosine-distance values (lower is closer), never confidence percentages.

## Supported files and limits

- PDF, plain text (`.txt`), and Markdown (`.md`)
- Maximum upload size: 25 MB
- Scanned/image-only PDFs need OCR before upload; this app extracts embedded PDF text and does not run OCR.
- The sample guide is beginner learning material; all displayed operation details and metrics come from actual processing of the selected or uploaded document.
