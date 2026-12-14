import time
from dataclasses import dataclass

import httpx


SYSTEM_PROMPT = (
    "Answer only from the provided source passages. Cite claims with the exact "
    "source labels, including document and chunk IDs. If the passages do not "
    "contain the answer, say that the documents do not provide it. Do not invent "
    "facts or citations."
)


class GenerationUnavailable(Exception):
    def __init__(self, message: str, request_sent: bool | None = False):
        super().__init__(message)
        self.request_sent = request_sent


@dataclass(frozen=True)
class PreparedGeneration:
    model: str
    system_prompt: str
    context: str
    prompt: str
    request_payload: dict

    @property
    def full_prompt(self) -> str:
        return f"System instructions:\n{self.system_prompt}\n\n{self.prompt}"


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    model: str
    prepared: PreparedGeneration
    duration_ms: float


def _build_context_and_prompt(question: str, matches: list[dict]) -> tuple[str, str]:
    context = "\n\n".join(
        f"[Source: {item['metadata']['filename']}, chunk "
        f"{item['metadata']['chunk_index'] + 1}; document ID "
        f"{item['metadata'].get('document_id', 'not recorded')}; chunk ID "
        f"{item.get('id', item['metadata'].get('chunk_id', 'not recorded'))}]\n"
        f"{item['text']}"
        for item in matches
    )
    prompt = (
        f"Retrieved source passages:\n{context}\n\n"
        f"Question:\n{question}\n\nAnswer:"
    )
    return context, prompt


class OllamaGenerator:
    provider_name = "ollama"
    provider_label = "Ollama"

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def status(self) -> dict:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=1.5)
        except (httpx.ConnectError, httpx.TimeoutException):
            return {"reachable": False, "model_available": False}
        response.raise_for_status()
        models = response.json().get("models", [])
        model_available = any(item.get("name") == self.model for item in models)
        return {"reachable": True, "model_available": model_available}

    def prepare(self, question: str, matches: list[dict]) -> PreparedGeneration:
        context, prompt = _build_context_and_prompt(question, matches)
        request_payload = {
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        return PreparedGeneration(
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            context=context,
            prompt=prompt,
            request_payload=request_payload,
        )

    def generate(self, prepared: PreparedGeneration) -> GenerationResult:
        started = time.perf_counter()
        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json=prepared.request_payload,
                timeout=120,
            )
            response.raise_for_status()
        except httpx.ConnectError as error:
            raise GenerationUnavailable(
                "Ollama is not reachable. Install and start Ollama to generate answers."
            ) from error
        except httpx.TimeoutException as error:
            raise GenerationUnavailable(
                "The Ollama request timed out; delivery status is unknown.",
                request_sent=None,
            ) from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise GenerationUnavailable(
                    f"Ollama could not find model {self.model}. "
                    f"Run `ollama pull {self.model}`.",
                    request_sent=True,
                ) from error
            raise GenerationUnavailable(
                f"Ollama returned HTTP {error.response.status_code}.",
                request_sent=True,
            ) from error
        except httpx.RequestError as error:
            raise GenerationUnavailable(
                f"Ollama request failed: {error}",
                request_sent=None,
            ) from error

        try:
            payload = response.json()
        except ValueError as error:
            raise GenerationUnavailable(
                "Ollama returned an invalid JSON response.",
                request_sent=True,
            ) from error
        answer = payload.get("response") if isinstance(payload, dict) else None
        if not isinstance(answer, str) or not answer.strip():
            raise GenerationUnavailable(
                "Ollama returned an empty or malformed answer.",
                request_sent=True,
            )
        duration_ms = (time.perf_counter() - started) * 1000
        return GenerationResult(
            answer=answer.strip(),
            model=self.model,
            prepared=prepared,
            duration_ms=round(duration_ms, 3),
        )


class GeminiGenerator:
    """Answer generator backed by the Google Gemini REST API."""

    provider_name = "gemini"
    provider_label = "Google Gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ):
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url.rstrip("/")

    def status(self) -> dict:
        if not self.api_key:
            return {"reachable": False, "model_available": False, "configured": False}
        try:
            response = httpx.get(
                f"{self.base_url}/models/{self.model}",
                headers={"x-goog-api-key": self.api_key},
                timeout=3.0,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError):
            return {"reachable": False, "model_available": False, "configured": True}
        if response.status_code == 200:
            return {"reachable": True, "model_available": True, "configured": True}
        return {
            "reachable": True,
            "model_available": False,
            "configured": True,
            "error": f"Gemini returned HTTP {response.status_code} for model {self.model}.",
        }

    def prepare(self, question: str, matches: list[dict]) -> PreparedGeneration:
        context, prompt = _build_context_and_prompt(question, matches)
        request_payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0},
        }
        return PreparedGeneration(
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            context=context,
            prompt=prompt,
            request_payload=request_payload,
        )

    def generate(self, prepared: PreparedGeneration) -> GenerationResult:
        if not self.api_key:
            raise GenerationUnavailable(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY to generate answers with Google Gemini."
            )
        started = time.perf_counter()
        try:
            response = httpx.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key},
                json=prepared.request_payload,
                timeout=60,
            )
            response.raise_for_status()
        except httpx.ConnectError as error:
            raise GenerationUnavailable(
                "Google Gemini API is not reachable from this server."
            ) from error
        except httpx.TimeoutException as error:
            raise GenerationUnavailable(
                "The Google Gemini request timed out; delivery status is unknown.",
                request_sent=None,
            ) from error
        except httpx.HTTPStatusError as error:
            status_code = error.response.status_code
            if status_code in (401, 403):
                raise GenerationUnavailable(
                    "Google Gemini rejected the API key. Check GEMINI_API_KEY.",
                    request_sent=True,
                ) from error
            if status_code == 404:
                raise GenerationUnavailable(
                    f"Google Gemini model {self.model} was not found.",
                    request_sent=True,
                ) from error
            if status_code == 429:
                raise GenerationUnavailable(
                    "Google Gemini rate limit or quota exceeded.",
                    request_sent=True,
                ) from error
            raise GenerationUnavailable(
                f"Google Gemini returned HTTP {status_code}.",
                request_sent=True,
            ) from error
        except httpx.RequestError as error:
            raise GenerationUnavailable(
                f"Google Gemini request failed: {error}",
                request_sent=None,
            ) from error

        try:
            payload = response.json()
        except ValueError as error:
            raise GenerationUnavailable(
                "Google Gemini returned an invalid JSON response.",
                request_sent=True,
            ) from error

        answer = _extract_gemini_text(payload)
        if not answer:
            block_reason = (
                (payload.get("promptFeedback") or {}).get("blockReason")
                if isinstance(payload, dict)
                else None
            )
            detail = (
                f"Google Gemini blocked the prompt ({block_reason})."
                if block_reason
                else "Google Gemini returned an empty or malformed answer."
            )
            raise GenerationUnavailable(detail, request_sent=True)

        duration_ms = (time.perf_counter() - started) * 1000
        return GenerationResult(
            answer=answer,
            model=self.model,
            prepared=prepared,
            duration_ms=round(duration_ms, 3),
        )


def _extract_gemini_text(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return None
    text = "".join(
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()
    return text or None


def create_generator(settings) -> OllamaGenerator | GeminiGenerator:
    """Create the configured LLM generator (Gemini when API key is set, else Ollama)."""
    if settings.active_llm_provider == "gemini":
        return GeminiGenerator(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
        )
    return OllamaGenerator(settings.ollama_url, settings.ollama_model)
