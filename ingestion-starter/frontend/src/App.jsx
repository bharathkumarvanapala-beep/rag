import { useCallback, useEffect, useState } from "react";
import "./App.css";

async function requestJson(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the backend. Start FastAPI on port 8001 and retry.");
  }

  const result = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(result?.detail || `The backend returned HTTP ${response.status}.`);
  }
  return result;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} bytes`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function App() {
  const [page, setPage] = useState("upload");
  const [file, setFile] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [inspection, setInspection] = useState(null);
  const [inspectionLoading, setInspectionLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState({
    type: "info",
    message: "Ready. Choose a UTF-8 .txt file to begin.",
  });

  const loadDocuments = useCallback(async () => {
    try {
      const result = await requestJson("/api/documents");
      setDocuments(result.documents);
      setSelectedId((current) => current || result.documents[0]?.id || "");
    } catch (error) {
      setStatus({ type: "error", message: error.message });
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    let active = true;
    if (page !== "inspector" || !selectedId) {
      setInspection(null);
      setInspectionLoading(false);
      return () => {
        active = false;
      };
    }

    setInspection(null);
    setInspectionLoading(true);
    requestJson(`/api/documents/${encodeURIComponent(selectedId)}`)
      .then((result) => {
        if (active) setInspection(result);
      })
      .catch((error) => {
        if (active) setStatus({ type: "error", message: error.message });
      })
      .finally(() => {
        if (active) setInspectionLoading(false);
      });

    return () => {
      active = false;
    };
  }, [page, selectedId]);

  async function handleUpload(event) {
    event.preventDefault();
    if (!file) {
      setStatus({ type: "error", message: "Choose a .txt file before uploading." });
      return;
    }

    setUploading(true);
    setStatus({ type: "processing", message: `Uploading and extracting ${file.name}…` });
    const body = new FormData();
    body.append("file", file);

    try {
      const result = await requestJson("/api/documents", {
        method: "POST",
        body,
      });
      setDocuments((current) => [
        result.document,
        ...current.filter((item) => item.id !== result.document.id),
      ]);
      setSelectedId(result.document.id);
      setPage("inspector");
      setFile(null);
      event.target.reset();
      setStatus({
        type: "success",
        message: `Upload and UTF-8 extraction complete. ${result.document.extracted_characters} characters are ready to inspect.`,
      });
    } catch (error) {
      setStatus({ type: "error", message: error.message });
    } finally {
      setUploading(false);
    }
  }

  const metadata = inspection?.document;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="RAG Lab home">
          <span className="brand-mark">R</span>
          <span>RAG LAB <span className="brand-muted">/ INGESTION</span></span>
        </a>
        <span className="scope-tag">TXT only · no embeddings or vector database</span>
      </header>

      <main className="workspace">
        <section className="intro">
          <div>
            <p className="eyebrow">STEP 01 · DOCUMENT INGESTION</p>
            <h1>Start with the text.</h1>
            <p className="intro-copy">
              Upload a plain-text file, see what the backend extracted, and inspect its
              metadata. This starter focuses on ingestion only.
            </p>
          </div>
          <div className="flow-note">
            <span className="flow-icon" aria-hidden="true">01</span>
            <div>
              <strong>What happens now?</strong>
              <p>Upload → validate TXT → decode UTF-8 → save → inspect.</p>
            </div>
          </div>
        </section>

        <nav className="page-tabs" aria-label="Document tools">
          <button
            type="button"
            className={page === "upload" ? "tab active" : "tab"}
            aria-current={page === "upload" ? "page" : undefined}
            onClick={() => setPage("upload")}
          >
            Document Upload
          </button>
          <button
            type="button"
            className={page === "inspector" ? "tab active" : "tab"}
            aria-current={page === "inspector" ? "page" : undefined}
            onClick={() => setPage("inspector")}
          >
            Document Inspector
            {documents.length > 0 && <span className="tab-count">{documents.length}</span>}
          </button>
        </nav>

        <div className={`status-banner ${status.type}`} role={status.type === "error" ? "alert" : "status"} aria-live="polite">
          <span className="status-dot" aria-hidden="true" />
          <span>{status.message}</span>
        </div>

        {page === "upload" ? (
          <section className="content-grid" aria-labelledby="upload-title">
            <div className="panel upload-panel">
              <div className="panel-heading">
                <div>
                  <p className="eyebrow">SEND A SOURCE FILE</p>
                  <h2 id="upload-title">Upload a TXT document</h2>
                </div>
                <span className="step-chip">INGEST</span>
              </div>
              <p className="panel-copy">
                The backend checks the extension and UTF-8 encoding, then saves the
                original file outside the application source.
              </p>

              <form className="upload-form" onSubmit={handleUpload}>
                <label className="file-drop" htmlFor="document-file">
                  <span className="upload-icon" aria-hidden="true">↑</span>
                  <strong>{file ? file.name : "Choose a .txt file"}</strong>
                  <span>Plain text · UTF-8 · up to 10 MB</span>
                  <input
                    id="document-file"
                    type="file"
                    accept=".txt,text/plain"
                    onChange={(event) => {
                      setFile(event.target.files?.[0] || null);
                      setStatus({
                        type: "info",
                        message: event.target.files?.[0]
                          ? `${event.target.files[0].name} selected. Ready to upload.`
                          : "Ready. Choose a UTF-8 .txt file to begin.",
                      });
                    }}
                  />
                </label>
                {file && (
                  <div className="selected-file">
                    <span>Selected file</span>
                    <strong>{file.name}</strong>
                    <span>{formatBytes(file.size)}</span>
                  </div>
                )}
                <button className="primary-button" type="submit" disabled={!file || uploading}>
                  {uploading ? "Processing document…" : "Upload and inspect text"}
                  {!uploading && <span aria-hidden="true">→</span>}
                </button>
              </form>
            </div>

            <aside className="panel steps-panel">
              <p className="eyebrow">INGESTION CHECKLIST</p>
              <h2>One step at a time</h2>
              <ol className="checklist">
                <li><span>1</span><div><strong>Choose</strong><p>Select a TXT file from your computer.</p></div></li>
                <li><span>2</span><div><strong>Validate</strong><p>The API checks file type, size, and text encoding.</p></div></li>
                <li><span>3</span><div><strong>Extract</strong><p>UTF-8 bytes become readable text characters.</p></div></li>
                <li><span>4</span><div><strong>Inspect</strong><p>Review the saved file metadata and exact extracted text.</p></div></li>
              </ol>
              <div className="next-step-note">
                <strong>Not included yet</strong>
                <p>Chunking, embeddings, vector search, and answer generation are intentionally out of scope.</p>
              </div>
            </aside>
          </section>
        ) : (
          <section className="panel inspector-panel" aria-labelledby="inspector-title">
            <div className="panel-heading inspector-heading">
              <div>
                <p className="eyebrow">BACKEND EXTRACTION RESULT</p>
                <h2 id="inspector-title">Document Inspector</h2>
              </div>
              <button className="secondary-button" type="button" onClick={loadDocuments}>
                Refresh list
              </button>
            </div>

            {documents.length > 0 && (
              <label className="document-select-label" htmlFor="document-select">
                Select an uploaded document
                <select
                  id="document-select"
                  value={selectedId}
                  onChange={(event) => setSelectedId(event.target.value)}
                >
                  {documents.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.filename} · {item.extracted_characters} characters
                    </option>
                  ))}
                </select>
              </label>
            )}

            {inspectionLoading ? (
              <div className="empty-state">Loading the saved document and extracted text…</div>
            ) : metadata ? (
              <>
                <dl className="metadata-grid">
                  <div><dt>Filename</dt><dd>{metadata.filename}</dd></div>
                  <div><dt>Extraction status</dt><dd><span className="complete-tag">{metadata.extraction_status}</span></dd></div>
                  <div><dt>File size</dt><dd>{formatBytes(metadata.file_bytes)}</dd></div>
                  <div><dt>Encoding</dt><dd>{metadata.encoding}</dd></div>
                  <div><dt>Content type</dt><dd>{metadata.content_type}</dd></div>
                  <div><dt>Extracted characters</dt><dd>{metadata.extracted_characters.toLocaleString()}</dd></div>
                  <div><dt>Uploaded</dt><dd>{new Date(metadata.uploaded_at).toLocaleString()}</dd></div>
                  <div className="id-field"><dt>Document ID</dt><dd>{metadata.id}</dd></div>
                </dl>
                <div className="extracted-section">
                  <div className="extracted-heading">
                    <div>
                      <p className="eyebrow">ACTUAL BACKEND OUTPUT</p>
                      <h3>Extracted text</h3>
                    </div>
                    <span>{metadata.extracted_characters.toLocaleString()} chars</span>
                  </div>
                  <pre className="extracted-text">{inspection.extracted_text || "(The uploaded file contains no text.)"}</pre>
                </div>
              </>
            ) : (
              <div className="empty-state">
                <span className="empty-icon" aria-hidden="true">TXT</span>
                <h3>No uploaded document selected</h3>
                <p>Upload a TXT file first. Its saved metadata and extracted text will appear here.</p>
                <button className="primary-button compact-button" type="button" onClick={() => setPage("upload")}>
                  Go to Document Upload <span aria-hidden="true">→</span>
                </button>
              </div>
            )}
          </section>
        )}

        <footer className="footer-note">
          <span>RAG LAB · INGESTION STARTER</span>
          <span>Local files are stored separately from source code.</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
