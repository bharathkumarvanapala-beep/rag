const $ = (selector) => document.querySelector(selector);
const fileInput = $("#file-input");
const uploadMessage = $("#upload-message");
const queryError = $("#query-error");
const answerPanel = $("#answer-panel");
const documentsList = $("#documents-list");
const filterSelect = $("#document-filter");
const chunkPageSize = 20;
const vectorPageSize = 20;
let documents = [];
let currentChunkOffset = 0;
let currentChunkTotal = 0;
let currentVectorOffset = 0;
let currentVectorTotal = 0;

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (response.status === 401 && url !== "/api/auth/login") {
    showAuthGate("Session expired. Sign in again.");
  }
  if (!response.ok) {
    const error = new Error(
      typeof payload.detail === "string"
        ? payload.detail
        : `Request failed (${response.status})`,
    );
    error.pipeline = payload.pipeline;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function showAuthGate(message = "") {
  $("#auth-gate").classList.remove("hidden");
  $("#app-main").classList.add("hidden");
  $("#logout-button").classList.add("hidden");
  $("#service-status").classList.remove("ready");
  $("#service-status").lastChild.textContent = " Protected · sign in required";
  $("#auth-error").textContent = message;
  $("#auth-password").focus();
}

function hideAuthGate(authEnabled) {
  $("#auth-gate").classList.add("hidden");
  $("#app-main").classList.remove("hidden");
  $("#logout-button").classList.toggle("hidden", !authEnabled);
  $("#auth-error").textContent = "";
}

function showError(target, error) {
  target.textContent = error.message || String(error);
  if (error.pipeline) {
    renderPipeline({
      operation_type: "failed operation",
      created_at: new Date().toISOString(),
      pipeline: error.pipeline,
      response: { status: "failed", error: error.message },
    });
  }
}

function createElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = String(text);
  return element;
}

function appendMetadata(container, items) {
  container.replaceChildren();
  for (const [label, value] of items) {
    const card = createElement("div", "metadata-item");
    card.append(
      createElement("span", "", label),
      createElement("strong", "", value ?? "—"),
    );
    container.append(card);
  }
}

function appendJson(container, title, value) {
  const heading = createElement("h4", "", title);
  const pre = createElement("pre", "stage-json");
  pre.textContent =
    value === undefined || value === null
      ? "No data was produced at this stage."
      : JSON.stringify(value, null, 2);
  container.append(heading, pre);
}

function renderPipeline(operation) {
  const monitor = $("#pipeline-monitor");
  monitor.replaceChildren();
  const timestamp = operation.created_at
    ? new Date(operation.created_at).toLocaleString()
    : "just now";
  $("#pipeline-operation").textContent =
    `${operation.operation_type || "operation"} · ${timestamp}` +
    (operation.document_id ? ` · document ${operation.document_id}` : "");

  const stages = operation.pipeline || [];
  if (!stages.length) {
    monitor.append(createElement("div", "empty-state", "No pipeline stages recorded."));
    return;
  }
  for (const stage of stages) {
    const details = createElement("details", "monitor-stage");
    const summary = createElement("summary");
    summary.append(
      createElement("strong", "", stage.name || stage.id),
      createElement("span", `status-pill ${stage.status}`, stage.status),
      createElement(
        "span",
        "section-hint",
        `${Number(stage.duration_ms || 0).toFixed(3)} ms`,
      ),
    );
    const body = createElement("div", "monitor-stage-content");
    body.append(createElement("p", "stage-purpose", stage.purpose || ""));
    appendJson(body, "Input", stage.input);
    appendJson(body, "Output", stage.output);
    if (stage.error) {
      body.append(createElement("div", "explorer-error", `Why it failed: ${stage.error}`));
    }
    details.append(summary, body);
    monitor.append(details);
  }
}

async function loadStatus() {
  const status = await api("/api/status");
  const llm = status.llm || {
    provider: "ollama",
    label: "Ollama",
    model: status.ollama_model,
    ...status.ollama,
  };
  let label;
  if (llm.model_available) {
    label = `${llm.label} ready · ${llm.model}`;
  } else if (llm.provider === "gemini") {
    label = llm.error
      ? `${llm.label} error · ${llm.error}`
      : llm.configured === false
        ? "Google Gemini API key not set · retrieval is still available"
        : `Google Gemini unreachable · retrieval is still available`;
  } else {
    label = llm.reachable
      ? `Ollama is running · pull ${llm.model} to generate answers`
      : "Ollama not connected · retrieval is still available";
  }
  const statusElement = $("#service-status");
  statusElement.lastChild.textContent = ` ${label}`;
  statusElement.classList.toggle("ready", Boolean(llm.model_available));
  $("#data-location").textContent = `Data: ${status.data_dir}`;
  $("#upload-chunk-size").value = status.chunk_size;
  $("#upload-overlap").value = status.chunk_overlap;
}

function fillDocumentSelect(select, prompt, selectedValue = "") {
  select.replaceChildren(new Option(prompt, ""));
  for (const item of documents) {
    select.add(new Option(`${item.filename} · ${item.chunks} chunks`, item.id));
  }
  if (documents.some((item) => item.id === selectedValue)) {
    select.value = selectedValue;
  }
}

async function loadDocuments() {
  const response = await api("/api/documents");
  documents = response.documents;
  $("#document-count").textContent = documents.length;
  documentsList.replaceChildren();
  const previousFilter = filterSelect.value;
  fillDocumentSelect(filterSelect, "All documents", previousFilter);
  for (const [selector, prompt] of [
    ["#document-inspector-select", "Select a document"],
    ["#chunk-document-select", "Select a document"],
    ["#embedding-document-select", "Select a document"],
    ["#experiment-document-select", "Select a document"],
  ]) {
    const select = $(selector);
    const previous = select.value;
    fillDocumentSelect(select, prompt, previous);
  }

  if (!documents.length) {
    documentsList.append(
      createElement("div", "empty-state", "No documents yet. Upload one to start exploring."),
    );
    return;
  }

  for (const doc of documents) {
    const row = createElement("article", "document-row");
    const icon = createElement("span", "file-icon", doc.filename.split(".").pop());
    const details = createElement("div");
    const name = createElement("div", "document-name", doc.filename);
    name.title = doc.filename;
    const meta = createElement(
      "div",
      "document-meta",
      `${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"} · ${doc.extraction_status || "legacy record"}`,
    );
    details.append(name, meta);

    const actions = createElement("div", "document-actions");
    const inspect = createElement("button", "text-button", "Inspect");
    inspect.addEventListener("click", () => inspectDocument(doc.id));
    const remove = createElement("button", "text-button delete", "Delete");
    remove.addEventListener("click", () => deleteDocument(doc));
    actions.append(inspect, remove);
    row.append(icon, details, actions);
    documentsList.append(row);
  }
}

function uploadSettings() {
  return {
    chunkSize: Number($("#upload-chunk-size").value),
    overlap: Number($("#upload-overlap").value),
  };
}

async function upload(file) {
  uploadMessage.textContent = `Extracting, chunking, and embedding ${file.name}…`;
  const form = new FormData();
  const settings = uploadSettings();
  form.append("file", file);
  form.append("chunk_size", settings.chunkSize);
  form.append("overlap", settings.overlap);
  try {
    const result = await api("/api/documents", { method: "POST", body: form });
    uploadMessage.textContent =
      `Indexed ${result.filename}: ${result.chunks} chunks · ` +
      `${result.vector_dimensions} dimensions · ${result.embedding_model}.`;
    renderPipeline({
      operation_type: "document ingestion",
      created_at: result.created_at,
      document_id: result.id,
      pipeline: result.pipeline,
    });
    await loadDocuments();
    await refreshVectorStore();
    await loadDocumentExplorers(result.id);
  } catch (error) {
    showError(uploadMessage, error);
  }
}

async function loadSampleDocument() {
  const button = $("#load-sample");
  button.disabled = true;
  uploadMessage.textContent = "Ingesting the sample guide through the real pipeline…";
  try {
    const settings = uploadSettings();
    const result = await api(
      `/api/documents/sample?chunk_size=${settings.chunkSize}&overlap=${settings.overlap}`,
      { method: "POST" },
    );
    uploadMessage.textContent =
      `Indexed sample: ${result.chunks} chunks · ${result.vector_dimensions} dimensions.`;
    renderPipeline({
      operation_type: "sample document ingestion",
      created_at: result.created_at,
      document_id: result.id,
      pipeline: result.pipeline,
    });
    await loadDocuments();
    await refreshVectorStore();
    await loadDocumentExplorers(result.id);
    $("#experiment-document-select").value = result.id;
  } catch (error) {
    showError(uploadMessage, error);
  } finally {
    button.disabled = false;
  }
}

async function inspectDocument(id) {
  try {
    const result = await api(`/api/documents/${encodeURIComponent(id)}/chunks?limit=100`);
    $("#chunks-title").textContent = result.document.filename;
    const content = $("#chunks-content");
    content.replaceChildren();
    for (const chunk of result.chunks) {
      const card = createElement("article", "chunk-card");
      const reference = chunk.page_numbers?.length
        ? ` · page ${chunk.page_numbers.join(", ")}`
        : chunk.page_numbers === null
          ? " · original page reference not recorded"
          : "";
      card.append(
        createElement(
          "h3",
          "",
          `Chunk ${chunk.index + 1} · ${chunk.character_count} chars · ${chunk.word_count} words${reference}`,
        ),
        createElement("p", "", chunk.text),
      );
      content.append(card);
    }
    $("#chunks-dialog").showModal();
  } catch (error) {
    showError(uploadMessage, error);
  }
}

async function deleteDocument(doc) {
  if (!window.confirm(`Delete "${doc.filename}" and its stored chunks?`)) return;
  try {
    await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    uploadMessage.textContent = `Deleted ${doc.filename} and its indexed chunks.`;
    await loadDocuments();
    await refreshVectorStore();
  } catch (error) {
    showError(uploadMessage, error);
  }
}

function renderAnswer(result) {
  answerPanel.replaceChildren();
  answerPanel.classList.remove("hidden");

  const heading = createElement("div", "answer-title");
  heading.append(
    createElement("span", "", "Response"),
    createElement(
      "span",
      "generation-tag",
      {
        generated: `Generated · ${result.model}`,
        unavailable: "Retrieved · generation unavailable",
        not_enough_relevant_context: "No relevant context found",
        error: "Generation failed",
      }[result.generation_status] || result.generation_status,
    ),
  );
  const answer = createElement("p", "answer-text", result.answer);
  answerPanel.append(heading, answer);

  if (result.sources.length) {
    const sourcesHeading = createElement("div", "sources-heading");
    const contextStatus =
      result.llm_inspector?.request_sent === true
        ? "Context sent"
        : result.llm_inspector?.request_sent === null
          ? "Request delivery unknown"
          : "Context prepared (not sent)";
    sourcesHeading.append(
      createElement(
        "span",
        "",
        result.generation_status === "not_enough_relevant_context"
          ? `Nearest candidates · none met the relevance threshold (${result.sources.length})`
          : `${contextStatus} · ${result.sources.filter((source) => source.relevant).length} relevant of ${result.sources.length} candidates`,
      ),
      createElement("span", "metric-label", result.metric),
    );
    answerPanel.append(sourcesHeading);
    for (const source of result.sources) {
      const card = createElement("article", "source-card");
      const meta = createElement("div", "source-meta");
      meta.append(
        createElement(
          "span",
          "",
          `#${source.rank} [${source.filename}, chunk ${source.chunk_index + 1}]`,
        ),
        createElement("span", "distance-value", `Chunk ID: ${source.id}`),
        createElement(
          "span",
          "distance-value",
          source.relevant ? "selected for context" : "excluded by relevance cutoff",
        ),
        createElement(
          "span",
          "distance-value",
          `Cosine distance: ${source.distance.toFixed(4)}`,
        ),
      );
      card.append(meta, createElement("p", "source-text", source.text));
      answerPanel.append(card);
    }
  }
}

function renderRetrieval(result) {
  appendMetadata($("#retrieval-summary"), [
    ["Original query", result.question],
    ["Top-K requested", result.top_k],
    ["Embedding model", result.embedding_model],
    ["Vector dimensions", result.query_vector_dimensions],
    ["Embedding time", `${result.embedding_time_ms} ms`],
    ["Chroma retrieval time", `${result.retrieval_time_ms} ms`],
    ["Relevance cutoff", result.relevance_threshold],
    ["Metric", result.metric],
  ]);
  const vector = $("#retrieval-vector");
  vector.replaceChildren(
    createElement("h4", "", "Actual query embedding preview"),
    createElement(
      "p",
      "",
      result.query_embedding
        ? `First ${result.query_vector_preview.length} values of ${result.query_vector_dimensions} dimensions.`
        : "No vector was created because the collection has no records.",
    ),
    createElement("pre", "vector-preview", JSON.stringify(result.query_vector_preview)),
  );
  const list = $("#retrieval-results");
  list.replaceChildren();
  for (const source of result.sources) {
    const card = createElement("article", "source-inspector-card");
    const head = createElement("div", "source-inspector-head");
    head.append(
      createElement("span", "rank-pill", `Rank ${source.rank}`),
      createElement("strong", "", source.id),
      createElement(
        "span",
        `status-pill ${source.relevant ? "complete" : "skipped"}`,
        source.relevant ? "within relevance threshold" : "outside relevance threshold",
      ),
    );
    card.append(head);
    const stats = createElement("div", "chunk-stats");
    stats.append(
      createElement("span", "", `[${source.filename}, chunk ${source.chunk_index + 1}]`),
      createElement("span", "", `Cosine distance: ${source.distance.toFixed(6)}`),
      createElement(
        "span",
        "",
        `Extracted characters ${source.start_char ?? "—"}–${source.end_char ?? "—"}`,
      ),
      createElement(
        "span",
        "",
        source.page_numbers?.length
          ? `PDF page(s) ${source.page_numbers.join(", ")}`
          : source.page_numbers === null
            ? "Original page reference not recorded"
            : "Source page: text document",
      ),
    );
    card.append(stats, createElement("p", "source-inspector-text", source.text));
    list.append(card);
  }
  if (!result.sources.length) {
    list.append(
      createElement("div", "empty-state", "ChromaDB returned no records for this query."),
    );
  }
}

function renderLlmInspector(result) {
  const inspector = result.llm_inspector;
  const providerLabel = inspector.provider_label || "Ollama";
  appendMetadata($("#llm-summary"), [
    ["Provider", providerLabel],
    ["Configured model", inspector.model],
    ["Request status", inspector.status],
    [
      `Request sent to ${providerLabel}`,
      inspector.request_sent === null
        ? "Unknown (timeout)"
        : inspector.request_sent
          ? "Yes"
          : "No",
    ],
    ["Processing time", `${inspector.duration_ms} ms`],
  ]);
  const panel = $("#llm-inspector");
  panel.replaceChildren();
  panel.append(
    createElement(
      "p",
      inspector.error ? "explorer-error" : "stage-purpose",
      inspector.error || "Only passages selected by retrieval are included in this request.",
    ),
  );
  appendJson(panel, "System instructions", inspector.system_prompt);
  appendJson(panel, "Retrieved context", inspector.context);
  appendJson(
    panel,
    inspector.request_sent === null
      ? `Prepared prompt (${providerLabel} delivery status unknown)`
      : inspector.request_sent
        ? `Complete prompt sent to ${providerLabel}`
        : "Prepared prompt (not sent)",
    inspector.full_prompt,
  );
  appendJson(panel, `Exact ${providerLabel} request payload`, inspector.request_payload);
  appendJson(panel, "Generated response", inspector.response);
}

function updateQueryInspectors(result, savedOperation = null) {
  renderRetrieval(result);
  renderLlmInspector(result);
  renderPipeline(
    savedOperation || {
      operation_type: "question and answer",
      created_at: result.created_at,
      operation_id: result.operation_id,
      pipeline: result.pipeline,
    },
  );
  $("#query-embedding-card").replaceChildren(
    createElement("h4", "", `Question embedding · ${result.embedding_model}`),
    createElement(
      "p",
      "",
      `${result.query_vector_dimensions} actual dimensions; first ${result.query_vector_preview.length} values:`,
    ),
    createElement("pre", "vector-preview", JSON.stringify(result.query_vector_preview)),
  );
  $("#vector-records").dataset.latestQuery = result.question;
}

async function submitQuery(event) {
  event.preventDefault();
  queryError.textContent = "";
  answerPanel.classList.add("hidden");
  const button = $("#query-button");
  button.disabled = true;
  button.firstChild.textContent = "Tracing… ";
  try {
    const result = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: $("#question").value,
        document_id: filterSelect.value || null,
        top_k: Number($("#top-k").value),
      }),
    });
    renderAnswer(result);
    updateQueryInspectors(result);
  } catch (error) {
    showError(queryError, error);
  } finally {
    button.disabled = false;
    button.firstChild.textContent = "Run pipeline ";
  }
}

async function loadArchitecture() {
  const architecture = await api("/api/architecture");
  const componentList = $("#architecture-components");
  componentList.replaceChildren();
  const detail = $("#architecture-detail");
  for (const component of architecture.components) {
    const button = createElement("button", "architecture-node");
    button.type = "button";
    button.append(
      createElement("strong", "", component.name),
      createElement("span", "", component.module),
    );
    button.addEventListener("click", () => {
      componentList.querySelectorAll(".architecture-node").forEach((node) => {
        node.classList.remove("selected");
      });
      button.classList.add("selected");
      detail.replaceChildren(
        createElement("h4", "", component.name),
        createElement("p", "stage-purpose", component.purpose),
        createElement("p", "", `What enters: ${component.receives}`),
        createElement("p", "", `What comes out: ${component.produces}`),
        createElement("p", "", `Implemented in: ${component.module}`),
      );
    });
    componentList.append(button);
  }
  if (architecture.components.length) componentList.firstElementChild.click();
  const connections = $("#architecture-connections");
  connections.replaceChildren();
  for (const connection of architecture.connections) {
    connections.append(
      createElement(
        "div",
        "connection-item",
        `${connection.from} → ${connection.to} · ${connection.transport}`,
      ),
    );
  }
}

function renderDocumentInspection(result, appendText = false) {
  const info = result.document;
  appendMetadata($("#document-metadata"), [
    ["Filename", info.filename],
    ["Document ID", info.id],
    ["File type", info.media_type],
    ["Original file size", `${info.file_bytes.toLocaleString()} bytes`],
    ["Uploaded at", new Date(info.uploaded_at).toLocaleString()],
    ["Extraction status", info.extraction_status],
    ["Extraction method", info.extraction_metadata.extraction_method],
    ["Extracted characters", info.extracted_characters.toLocaleString()],
    ["PDF pages", info.extraction_metadata.page_count ?? "Not a PDF"],
    [
      "Chunk size / overlap",
      info.chunk_size
        ? `${info.chunk_size} / ${info.chunk_overlap} characters`
        : "Not recorded for this legacy document",
    ],
    ["Embedding model", result.embedding_model],
    ["Vector dimensions", result.vector_dimensions],
  ]);
  const textElement = $("#document-extracted-text");
  if (appendText) {
    textElement.textContent += result.extracted_text;
  } else {
    textElement.textContent = result.extracted_text || "No extracted text.";
  }
  $("#extracted-text-count").textContent =
    `${textElement.textContent.length.toLocaleString()} / ` +
    `${info.extracted_characters.toLocaleString()} characters shown`;
  const more = $("#load-more-text");
  more.dataset.documentId = info.id;
  more.dataset.nextOffset = String(result.text_offset + result.extracted_text.length);
  more.classList.toggle("hidden", !result.has_more_text);
  const original = $("#source-file-link");
  original.href = `/api/documents/${encodeURIComponent(info.id)}/file`;
  original.classList.remove("disabled-link");
  original.setAttribute("aria-disabled", "false");
}

async function loadDocumentInspection(id, offset = 0, appendText = false) {
  const result = await api(
    `/api/documents/${encodeURIComponent(id)}/inspection?text_offset=${offset}&text_limit=20000`,
  );
  renderDocumentInspection(result, appendText);
  return result;
}

async function loadChunkPage(id, offset = 0) {
  const result = await api(
    `/api/documents/${encodeURIComponent(id)}/chunks?limit=${chunkPageSize}&offset=${offset}`,
  );
  currentChunkOffset = offset;
  currentChunkTotal = result.total;
  $("#chunk-page-status").textContent =
    `${offset + 1}–${Math.min(offset + result.chunks.length, result.total)} of ${result.total}`;
  const list = $("#chunk-list");
  list.replaceChildren();
  for (const chunk of result.chunks) {
    const card = createElement("article", "chunk-inspector-card");
    const head = createElement("div", "chunk-inspector-head");
    head.append(
      createElement("span", "rank-pill", `Chunk ${chunk.index + 1}`),
      createElement("strong", "", chunk.id),
    );
    const stats = createElement("div", "chunk-stats");
    stats.append(
      createElement("span", "", `${chunk.character_count} characters`),
      createElement("span", "", `${chunk.word_count} words`),
      createElement(
        "span",
        "",
        chunk.overlap_chars === null
          ? "Overlap not recorded"
          : `${chunk.overlap_chars} overlap characters`,
      ),
      createElement(
        "span",
        "",
        chunk.start_char === null
          ? "Source character offsets not recorded"
          : `Source chars ${chunk.start_char}–${chunk.end_char}`,
      ),
      createElement(
        "span",
        "",
        chunk.page_numbers?.length
          ? `PDF page(s) ${chunk.page_numbers.join(", ")}`
          : chunk.page_numbers === null
            ? "Original page reference not recorded"
            : "Source page: text document",
      ),
    );
    const vectorLine = createElement(
      "pre",
      "vector-preview",
      `Stored vector · ${chunk.vector_dimensions} dimensions · first values: ${JSON.stringify(chunk.vector_preview)}`,
    );
    const fullButton = createElement("button", "text-button vector-preview-button", "Inspect full vector");
    fullButton.type = "button";
    fullButton.addEventListener("click", () => {
      loadFullVector(chunk.document_id || id, chunk.id, card);
    });
    card.append(head, stats, createElement("p", "chunk-inspector-text", chunk.text), vectorLine, fullButton);
    list.append(card);
  }
}

async function loadEmbeddings(id) {
  const result = await api(
    `/api/documents/${encodeURIComponent(id)}/chunks?limit=${chunkPageSize}&offset=0`,
  );
  appendMetadata($("#embedding-summary"), [
    ["Actual model", result.embedding_model],
    ["Vector dimensions", result.vector_dimensions],
    ["Embedding batch time", `${result.embedding_time_ms} ms`],
    ["Document", result.document.filename],
    ["Stored chunks", result.total],
    ["Showing", `first ${result.chunks.length}`],
  ]);
  const list = $("#embedding-vectors");
  list.replaceChildren();
  for (const chunk of result.chunks) {
    const card = createElement("article", "vector-record-card");
    const head = createElement("div", "vector-record-head");
    head.append(
      createElement("span", "rank-pill", `Chunk ${chunk.index + 1}`),
      createElement("strong", "", chunk.id),
    );
    const preview = createElement(
      "pre",
      "vector-preview",
      `Actual stored vector · ${chunk.vector_dimensions} dimensions\n${JSON.stringify(chunk.vector_preview)}`,
    );
    const button = createElement("button", "text-button vector-preview-button", "Load all dimensions");
    button.type = "button";
    button.addEventListener("click", () => {
      loadFullVector(id, chunk.id, card);
    });
    card.append(head, preview, button);
    list.append(card);
  }
}

async function loadDocumentExplorers(id) {
  if (!id) return;
  $("#document-inspector-select").value = id;
  $("#chunk-document-select").value = id;
  $("#embedding-document-select").value = id;
  $("#experiment-document-select").value = id;
  currentChunkOffset = 0;
  try {
    await Promise.all([
      loadDocumentInspection(id),
      loadChunkPage(id, 0),
      loadEmbeddings(id),
    ]);
  } catch (error) {
    showError(uploadMessage, error);
  }
}

async function loadFullVector(documentId, chunkId, destination) {
  try {
    const result = await api(
      `/api/documents/${encodeURIComponent(documentId)}/chunks/${encodeURIComponent(chunkId)}/vector`,
    );
    const existing = destination.querySelector(".vector-full");
    if (existing) {
      existing.remove();
      return;
    }
    const full = createElement(
      "pre",
      "vector-preview vector-full",
      `Full vector (${result.dimensions} dimensions)\n${JSON.stringify(result.vector, null, 2)}`,
    );
    destination.append(full);
  } catch (error) {
    destination.append(createElement("div", "explorer-error", error.message));
  }
}

async function refreshVectorStore() {
  const result = await api(
    `/api/vector-store?limit=${vectorPageSize}&offset=${currentVectorOffset}`,
  );
  currentVectorTotal = result.total_records;
  appendMetadata($("#vector-summary"), [
    ["Collection", result.collection],
    ["Metric", result.metric],
    ["Stored records", result.total_records],
    ["Embedding model", result.embedding_model],
    ["Storage path", result.storage_path],
  ]);
  $("#vector-page-status").textContent =
    result.records.length
      ? `${result.offset + 1}–${Math.min(result.offset + result.records.length, result.total_records)} of ${result.total_records}`
      : "No stored records";
  const list = $("#vector-records");
  list.replaceChildren();
  for (const record of result.records) {
    const card = createElement("article", "vector-record-card");
    const head = createElement("div", "vector-record-head");
    head.append(
      createElement("strong", "", record.id),
      createElement(
        "span",
        "",
        `[${record.metadata.filename}, chunk ${record.metadata.chunk_index + 1}]`,
      ),
    );
    const meta = createElement("pre", "stage-json");
    meta.textContent = JSON.stringify(record.metadata, null, 2);
    const vector = createElement(
      "pre",
      "vector-preview",
      `Stored vector · ${record.vector_dimensions} dimensions\n${JSON.stringify(record.vector_preview)}`,
    );
    const inspect = createElement("button", "text-button vector-preview-button", "Inspect full vector");
    inspect.type = "button";
    inspect.addEventListener("click", () => {
      loadFullVector(record.metadata.document_id, record.id, card);
    });
    card.append(
      head,
      createElement("p", "vector-record-text", record.text),
      meta,
      vector,
      inspect,
    );
    list.append(card);
  }
}

async function loadLatestOperation() {
  const { operation } = await api("/api/operations/latest");
  if (!operation) {
    renderPipeline({ operation_type: "no operations yet", pipeline: [] });
    return;
  }
  renderPipeline(operation);
  const response = operation.response;
  if (operation.operation_type === "query" && response?.sources) {
    const hasUnavailableSource = response.sources.some(
      (source) => !documents.some((doc) => doc.id === source.document_id),
    );
    if (hasUnavailableSource || !response.sources.length) {
      $("#pipeline-operation").textContent +=
        " · historical trace (no current source documents are attached)";
      return;
    }
    renderAnswer(response);
    updateQueryInspectors(response, operation);
  }
}

async function runChunkExperiment() {
  const errorBox = $("#experiment-error");
  const results = $("#experiment-results");
  errorBox.textContent = "";
  results.replaceChildren();
  const id = $("#experiment-document-select").value;
  if (!id) {
    errorBox.textContent = "Select a document before running an experiment.";
    return;
  }
  const button = $("#run-experiment");
  button.disabled = true;
  button.firstChild.textContent = "Embedding preview… ";
  try {
    const result = await api("/api/experiments/chunks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: id,
        question: $("#experiment-question").value,
        chunk_size: Number($("#experiment-chunk-size").value),
        overlap: Number($("#experiment-overlap").value),
        top_k: Number($("#experiment-top-k").value),
      }),
    });
    const baseline = createElement("section", "experiment-column");
    baseline.append(
      createElement("h4", "", "Stored ChromaDB results"),
      createElement(
        "p",
        "",
        `${result.baseline.chunks_total} stored chunks · size ${result.baseline.chunk_size} · overlap ${result.baseline.overlap}`,
      ),
    );
    const preview = createElement("section", "experiment-column");
    preview.append(
      createElement("h4", "", "Re-chunked in-memory preview (not stored)"),
      createElement(
        "p",
        "",
        `${result.experiment.chunks_total} preview chunks · size ${result.experiment.chunk_size} · overlap ${result.experiment.overlap}`,
      ),
    );
    for (const match of result.baseline.results) appendExperimentMatch(baseline, match);
    for (const match of result.experiment.results) appendExperimentMatch(preview, match);
    results.append(baseline, preview);
    renderPipeline({
      operation_type: "chunk and Top-K experiment",
      created_at: result.created_at,
      operation_id: result.operation_id,
      document_id: id,
      pipeline: result.pipeline,
    });
    await refreshVectorStore();
  } catch (error) {
    showError(errorBox, error);
  } finally {
    button.disabled = false;
    button.firstChild.textContent = "Compare real retrieval ";
  }
}

function appendExperimentMatch(container, match) {
  const card = createElement("article", "source-inspector-card");
  const label = match.id.startsWith("preview:")
    ? `Preview chunk ${match.index + 1}`
    : `Stored rank ${match.rank} · ${match.metadata.filename} chunk ${match.metadata.chunk_index + 1}`;
  card.append(
    createElement("div", "source-inspector-head", label),
    createElement(
      "div",
      "chunk-stats",
      `Rank ${match.rank} · cosine distance ${match.distance.toFixed(6)} · ${match.character_count ?? match.text.length} chars · ${match.word_count ?? match.text.split(/\s+/).length} words`,
    ),
    createElement("p", "source-inspector-text", match.text),
  );
  container.append(card);
}

function selectExplorer(name) {
  for (const tab of $("#explorer-tabs").querySelectorAll("[data-explorer]")) {
    const selected = tab.dataset.explorer === name;
    tab.setAttribute("aria-selected", String(selected));
  }
  for (const view of document.querySelectorAll("[data-explorer-view]")) {
    const selected = view.dataset.explorerView === name;
    view.hidden = !selected;
    view.classList.toggle("active", selected);
  }
  if (name === "vectors") refreshVectorStore().catch((error) => showError($("#vector-records"), error));
}

$("#query-form").addEventListener("submit", submitQuery);
fileInput.addEventListener("change", async () => {
  const [file] = fileInput.files;
  if (file) await upload(file);
  fileInput.value = "";
});
$("#load-sample").addEventListener("click", loadSampleDocument);
$("#refresh-documents").addEventListener("click", () => {
  loadDocuments().catch((error) => showError(uploadMessage, error));
});
$("#close-dialog").addEventListener("click", () => $("#chunks-dialog").close());
$("#load-more-text").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  try {
    await loadDocumentInspection(
      button.dataset.documentId,
      Number(button.dataset.nextOffset),
      true,
    );
  } catch (error) {
    showError(uploadMessage, error);
  }
});
for (const selector of [
  "#document-inspector-select",
  "#chunk-document-select",
  "#embedding-document-select",
]) {
  $(selector).addEventListener("change", (event) => {
    if (event.target.value) {
      loadDocumentExplorers(event.target.value);
    }
  });
}
$("#chunk-document-select").addEventListener("change", (event) => {
  currentChunkOffset = 0;
});
$("#chunk-prev").addEventListener("click", () => {
  const id = $("#chunk-document-select").value;
  if (id && currentChunkOffset > 0) {
    loadChunkPage(id, Math.max(0, currentChunkOffset - chunkPageSize));
  }
});
$("#chunk-next").addEventListener("click", () => {
  const id = $("#chunk-document-select").value;
  if (id && currentChunkOffset + chunkPageSize < currentChunkTotal) {
    loadChunkPage(id, currentChunkOffset + chunkPageSize);
  }
});
$("#vector-prev").addEventListener("click", () => {
  if (currentVectorOffset > 0) {
    currentVectorOffset = Math.max(0, currentVectorOffset - vectorPageSize);
    refreshVectorStore().catch((error) => showError($("#vector-records"), error));
  }
});
$("#vector-next").addEventListener("click", () => {
  if (currentVectorOffset + vectorPageSize < currentVectorTotal) {
    currentVectorOffset += vectorPageSize;
    refreshVectorStore().catch((error) => showError($("#vector-records"), error));
  }
});
$("#run-experiment").addEventListener("click", runChunkExperiment);
$("#explorer-tabs").addEventListener("click", (event) => {
  const tab = event.target.closest("[data-explorer]");
  if (tab) selectExplorer(tab.dataset.explorer);
});

const dropZone = $("#drop-zone");
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  });
}
dropZone.addEventListener("drop", async (event) => {
  const [file] = event.dataTransfer.files;
  if (file) await upload(file);
});

$("#login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("#login-button");
  const passwordInput = $("#auth-password");
  button.disabled = true;
  $("#auth-error").textContent = "";
  try {
    const auth = await api("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: passwordInput.value }),
    });
    passwordInput.value = "";
    hideAuthGate(auth.auth_enabled);
    await loadWorkspace();
  } catch (error) {
    $("#auth-error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("#logout-button").addEventListener("click", async () => {
  await api("/api/auth/logout", { method: "POST" }).catch(() => {});
  showAuthGate();
});

async function loadWorkspace() {
  await Promise.all([loadStatus(), loadDocuments(), loadArchitecture()]);
  await loadLatestOperation();
  await refreshVectorStore();
}

async function initialize() {
  try {
    const auth = await api("/api/auth/status");
    if (auth.auth_enabled && !auth.authenticated) {
      showAuthGate();
      return;
    }
    hideAuthGate(auth.auth_enabled);
    await loadWorkspace();
  } catch (error) {
    showError(uploadMessage, error);
    $("#service-status").lastChild.textContent = ` ${error.message}`;
  }
}

initialize();
