"""Unit tests for Ollama client wrapper in llm.py using mocked HTTP calls."""

import io
import json
import urllib.error
import urllib.request

import pytest

import llm


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response stub for urllib.request.urlopen."""

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_generate_sends_expected_payload_and_returns_stripped_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_urlopen(request: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        return _FakeHTTPResponse(json.dumps({"response": "  Supervised learning uses labels. [1]  "}))

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "45")
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    output = llm.generate("Explain supervised learning.")
    assert output == "Supervised learning uses labels. [1]"
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["timeout"] == 45.0
    assert captured["payload"] == {
        "model": "qwen2.5:1.5b",
        "prompt": "Explain supervised learning.",
        "stream": False,
        "options": {"temperature": 0.0},
    }


def test_generate_validates_inputs_and_env_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        llm.generate("   ")
    with pytest.raises(ValueError):
        llm.generate("hello", timeout=0)

    monkeypatch.setenv("OLLAMA_BASE_URL", "ftp://invalid")
    with pytest.raises(llm.LLMError):
        llm.generate("hello")

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(llm.LLMError):
        llm.generate("hello")


def test_generate_handles_http_connection_and_timeout_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)

    def _http_404(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/generate",
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"model not found"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _http_404)
    with pytest.raises(llm.LLMUnavailableError, match="unavailable"):
        llm.generate("hello", model="missing-model")

    def _http_500(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/generate",
            code=500,
            msg="Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"internal stack trace"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _http_500)
    with pytest.raises(llm.LLMError, match="HTTP error 500"):
        llm.generate("hello")

    def _conn_refused(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _conn_refused)
    with pytest.raises(llm.LLMUnavailableError, match="Unable to connect"):
        llm.generate("hello")

    def _timed_out(*args: object, **kwargs: object) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timed_out)
    with pytest.raises(llm.LLMUnavailableError, match="timed out"):
        llm.generate("hello")


@pytest.mark.parametrize(
    "raw_body",
    [
        "not-json",
        json.dumps(["unexpected", "list"]),
        json.dumps({}),
        json.dumps({"response": "   "}),
    ],
)
def test_generate_rejects_malformed_or_empty_responses(
    raw_body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *args, **kwargs: _FakeHTTPResponse(raw_body),
    )
    with pytest.raises(llm.LLMError):
        llm.generate("hello")
