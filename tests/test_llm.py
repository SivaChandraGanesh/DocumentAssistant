"""Unit tests for local-only Ollama client wrapper in llm.py using mocked HTTP."""

import io
import json
import urllib.error
import urllib.request

import pytest

import llm


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response stub for urllib opener."""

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

    def _fake_open(request: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        return _FakeHTTPResponse(
            json.dumps({"response": "  Supervised learning uses labels. [1]  "})
        )

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "45")
    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _fake_open)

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


@pytest.mark.parametrize(
    "valid_url",
    [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
    ],
)
def test_get_base_url_allows_approved_loopback_hosts(
    valid_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", valid_url)
    assert llm.get_base_url() == valid_url


@pytest.mark.parametrize(
    "blocked_url",
    [
        "https://api.openai.com",
        "https://api.anthropic.com",
        "http://example.com:11434",
        "http://192.168.1.10:11434",
        "http://127.0.0.1.evil.com:11434",
        "http://127.0.0.1:11434@evil.com",
        "http://127.0.0.1:11434/proxy",
        "http://127.0.0.1:11434?host=evil.com",
        "ftp://127.0.0.1:11434",
    ],
)
def test_external_or_malformed_base_urls_are_blocked(
    blocked_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", blocked_url)
    with pytest.raises(llm.LLMError):
        llm.generate("hello")


@pytest.mark.parametrize(
    "blocked_model",
    [
        "qwen3-coder:480b-cloud",
        "deepseek-v3.1:671b-cloud",
        "llama3:cloud",
        "https://example.com/model",
        "   ",
    ],
)
def test_cloud_or_remote_model_tags_are_blocked(
    blocked_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", blocked_model)
    with pytest.raises(llm.LLMError):
        llm.generate("hello")


def test_opener_disables_proxies_and_blocks_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python 3.11's build_opener omits an empty ProxyHandler({}) from handlers
    # while still suppressing the default environment-reading ProxyHandler.
    proxy_handlers = [
        handler
        for handler in llm._LOCAL_ONLY_OPENER.handlers
        if isinstance(handler, urllib.request.ProxyHandler)
    ]
    assert proxy_handlers == []

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    env_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        llm._NoRedirectHandler(),
    )
    assert not any(
        isinstance(handler, urllib.request.ProxyHandler)
        for handler in env_opener.handlers
    )

    redirect_handlers = [
        handler
        for handler in llm._LOCAL_ONLY_OPENER.handlers
        if isinstance(handler, urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    assert isinstance(redirect_handlers[0], llm._NoRedirectHandler)

    redirect_handler = llm._NoRedirectHandler()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate")
    with pytest.raises(urllib.error.HTTPError, match="redirects are disabled"):
        redirect_handler.redirect_request(
            req, io.BytesIO(b""), 302, "Found", {}, "https://api.openai.com/v1/chat"  # type: ignore[arg-type]
        )

    def _redirect_error(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/generate",
            code=302,
            msg="Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _redirect_error)
    with pytest.raises(llm.LLMError, match="redirects are disabled"):
        llm.generate("hello")


def test_generate_validates_inputs_and_env_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        llm.generate("   ")
    with pytest.raises(ValueError):
        llm.generate("hello", timeout=0)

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

    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _http_404)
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

    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _http_500)
    with pytest.raises(llm.LLMError, match="HTTP error 500"):
        llm.generate("hello")

    def _conn_refused(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _conn_refused)
    with pytest.raises(llm.LLMUnavailableError, match="Unable to connect"):
        llm.generate("hello")

    def _timed_out(*args: object, **kwargs: object) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm._LOCAL_ONLY_OPENER, "open", _timed_out)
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
        llm._LOCAL_ONLY_OPENER,
        "open",
        lambda *args, **kwargs: _FakeHTTPResponse(raw_body),
    )
    with pytest.raises(llm.LLMError):
        llm.generate("hello")
