import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2].parent / "rag-data"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RAG_DATA_DIR", str(DEFAULT_DATA_DIR)))
    )
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower()
    )
    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    )
    gemini_api_key: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )
    gemini_base_url: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        )
    )
    app_username: str = field(
        default_factory=lambda: os.getenv("APP_USERNAME", "admin").strip() or "admin"
    )
    app_password: str = field(default_factory=lambda: os.getenv("APP_PASSWORD", ""))
    app_session_secret: str = field(
        default_factory=lambda: os.getenv("APP_SESSION_SECRET", "")
    )
    expose_api_docs: bool = field(
        default_factory=lambda: os.getenv("EXPOSE_API_DOCS", "").strip().lower()
        in {"1", "true", "yes"}
    )
    max_upload_bytes: int = 25 * 1024 * 1024
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_limit: int = 5
    max_cosine_distance: float = 0.75

    @property
    def auth_enabled(self) -> bool:
        return bool(self.app_password)

    @property
    def active_llm_provider(self) -> str:
        if self.llm_provider in {"ollama", "gemini"}:
            return self.llm_provider
        return "gemini" if self.gemini_api_key else "ollama"

    @property
    def active_llm_model(self) -> str:
        if self.active_llm_provider == "gemini":
            return self.gemini_model
        return self.ollama_model

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "catalog.sqlite3"

    def prepare(self) -> None:
        for directory in (self.uploads_dir, self.models_dir, self.chroma_dir):
            directory.mkdir(parents=True, exist_ok=True)
