import httpx
import pytest

from rag_app.config import Settings
from rag_app.generation import (
    GeminiGenerator,
    GenerationUnavailable,
    OllamaGenerator,
    create_generator,
)


def test_prepared_ollama_payload_contains_exact_prompt_and_sources():
    generator = OllamaGenerator("http://localhost:11434", "qwen2.5:3b")
    prepared = generator.prepare(
        "What does this document teach?",
        [
            {
                "id": "doc123:1:chunk456",
                "metadata": {
                    "filename": "guide.txt",
                    "chunk_index": 1,
                    "document_id": "doc123",
                },
                "text": "Overlap preserves context between adjacent chunks.",
            }
        ],
    )

    assert prepared.request_payload["model"] == "qwen2.5:3b"
    assert prepared.request_payload["system"] == prepared.system_prompt
    assert prepared.request_payload["prompt"] == prepared.prompt
    assert "[Source: guide.txt, chunk 2; document ID doc123; chunk ID doc123:1:chunk456]" in prepared.prompt
    assert "What does this document teach?" in prepared.full_prompt


def test_http_response_failure_is_reported_as_sent(monkeypatch):
    def server_error(*_args, **_kwargs):
        return httpx.Response(
            500,
            request=httpx.Request("POST", "http://localhost:11434/api/generate"),
        )

    monkeypatch.setattr("rag_app.generation.httpx.post", server_error)
    generator = OllamaGenerator("http://localhost:11434", "qwen2.5:3b")
    prepared = generator.prepare("Question?", [])

    with pytest.raises(GenerationUnavailable) as error:
        generator.generate(prepared)

    assert error.value.request_sent is True
    assert "HTTP 500" in str(error.value)


def test_gemini_generator_prepares_payload_and_parses_response(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Overlap preserves context [Source: guide.txt, chunk 2]."}
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr("rag_app.generation.httpx.post", fake_post)
    generator = GeminiGenerator(api_key="test-secret-key", model="gemini-2.5-flash")
    prepared = generator.prepare(
        "What does overlap do?",
        [
            {
                "id": "doc123:1:chunk456",
                "metadata": {
                    "filename": "guide.txt",
                    "chunk_index": 1,
                    "document_id": "doc123",
                },
                "text": "Overlap preserves context.",
            }
        ],
    )

    assert "test-secret-key" not in str(prepared.request_payload)
    assert prepared.request_payload["system_instruction"]["parts"][0]["text"] == prepared.system_prompt
    result = generator.generate(prepared)

    assert result.answer == "Overlap preserves context [Source: guide.txt, chunk 2]."
    assert result.model == "gemini-2.5-flash"
    assert captured["headers"]["x-goog-api-key"] == "test-secret-key"
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")


def test_gemini_auth_error_is_reported_clearly(monkeypatch):
    def unauthorized(url, **_kwargs):
        return httpx.Response(401, request=httpx.Request("POST", url))

    monkeypatch.setattr("rag_app.generation.httpx.post", unauthorized)
    generator = GeminiGenerator(api_key="bad-key", model="gemini-2.5-flash")
    prepared = generator.prepare("Question?", [])

    with pytest.raises(GenerationUnavailable) as error:
        generator.generate(prepared)

    assert error.value.request_sent is True
    assert "GEMINI_API_KEY" in str(error.value)


def test_create_generator_prefers_gemini_when_api_key_set(tmp_path):
    ollama_settings = Settings(data_dir=tmp_path / "a", gemini_api_key="")
    assert isinstance(create_generator(ollama_settings), OllamaGenerator)

    gemini_settings = Settings(data_dir=tmp_path / "b", gemini_api_key="key-123")
    assert isinstance(create_generator(gemini_settings), GeminiGenerator)

    forced_ollama = Settings(
        data_dir=tmp_path / "c",
        llm_provider="ollama",
        gemini_api_key="key-123",
    )
    assert isinstance(create_generator(forced_ollama), OllamaGenerator)
