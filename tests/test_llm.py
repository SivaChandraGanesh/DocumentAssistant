"""Unit tests for the common chat-completions client in llm.py using mocked HTTP."""

import io
import json
import logging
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


def _chat_completion_json(
    content: str = "Answer text. [1]",
    usage: dict[str, int] | None = None,
) -> str:
    payload: dict[str, object] = {
        "choices": [{"message": {"role": "assistant", "content": content}}]
    }
    if usage is not None:
        payload["usage"] = usage
    return json.dumps(payload)


def _sample_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Be concise and grounded."},
        {"role": "user", "content": "Secret document phrase: Alpha-99."},
    ]


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_ALLOW_HOSTED",
        "LLM_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_ollama_default_payload_token_usage_and_no_api_key_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_API_KEY", "sk-never-send-to-ollama")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")
    captured: dict[str, object] = {}

    def _fake_open(request: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["payload"] = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        return _FakeHTTPResponse(
            _chat_completion_json(
                content="  Supervised learning uses labels. [1]  ",
                usage={"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            )
        )

    monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _fake_open)

    with caplog.at_level(logging.INFO, logger="llm"):
        result = llm.generate_chat(_sample_messages(), temperature=0.2)

    assert result == llm.ChatResult(
        text="Supervised learning uses labels. [1]",
        provider="ollama",
        model="qwen2.5:1.5b",
        prompt_tokens=20,
        completion_tokens=8,
        total_tokens=28,
    )
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["timeout"] == 45.0
    assert "authorization" not in captured["headers"]  # type: ignore[operator]
    assert captured["payload"] == {
        "model": "qwen2.5:1.5b",
        "messages": _sample_messages(),
        "temperature": 0.2,
        "stream": False,
    }
    assert "prompt_tokens=20" in caplog.text
    assert "completion_tokens=8" in caplog.text
    assert "total_tokens=28" in caplog.text
    assert "Alpha-99" not in caplog.text
    assert "sk-never-send-to-ollama" not in caplog.text


def test_missing_usage_metadata_returns_none_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(
        llm._NO_PROXY_NO_REDIRECT_OPENER,
        "open",
        lambda *args, **kwargs: _FakeHTTPResponse(_chat_completion_json("Hello.")),
    )
    result = llm.generate_chat(_sample_messages())
    assert result.text == "Hello."
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1"),
        ("http://localhost:11434/v1/", "http://localhost:11434/v1"),
        ("http://[::1]:11434", "http://[::1]:11434/v1"),
    ],
)
def test_ollama_allows_approved_loopback_hosts(
    raw_url: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_BASE_URL", raw_url)
    _, _, base_url, api_key, _ = llm.get_provider_config()
    assert base_url == expected
    assert api_key is None


@pytest.mark.parametrize(
    "blocked_url",
    [
        "https://api.openai.com/v1",
        "https://api.anthropic.com",
        "http://example.com:11434/v1",
        "http://192.168.1.10:11434/v1",
        "http://127.0.0.1.evil.com:11434",
        "http://127.0.0.1:11434@evil.com",
        "http://127.0.0.1:11434/proxy",
        "http://127.0.0.1:11434?host=evil.com",
        "ftp://127.0.0.1:11434",
    ],
)
def test_ollama_blocks_external_or_malformed_base_urls(
    blocked_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_BASE_URL", blocked_url)
    with pytest.raises(llm.LLMError):
        llm.generate_chat(_sample_messages())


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
def test_ollama_blocks_cloud_or_remote_model_tags(
    blocked_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_MODEL", blocked_model)
    with pytest.raises(llm.LLMError):
        llm.generate_chat(_sample_messages())


def test_hosted_openai_disabled_by_default_and_requires_key_and_trusted_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-mocked-key")
    with pytest.raises(llm.LLMError, match="disabled"):
        llm.generate_chat(_sample_messages())

    monkeypatch.setenv("LLM_ALLOW_HOSTED", "true")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="LLM_API_KEY"):
        llm.generate_chat(_sample_messages())

    monkeypatch.setenv("LLM_API_KEY", "sk-mocked-key")
    for untrusted_url, expected_match in (
        ("http://api.openai.com/v1", "restricted"),
        ("https://evil.example.com/v1", "restricted"),
        ("https://api.openai.com/v1?redirect=evil.com", "query strings"),
    ):
        monkeypatch.setenv("LLM_BASE_URL", untrusted_url)
        with pytest.raises(llm.LLMError, match=expected_match):
            llm.generate_chat(_sample_messages())

    # Unknown provider is rejected.
    monkeypatch.setenv("LLM_PROVIDER", "unknown-provider")
    with pytest.raises(llm.LLMError, match="Unsupported LLM_PROVIDER"):
        llm.generate_chat(_sample_messages())


def test_provider_switching_with_mocked_transport_and_no_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def _fake_open(request: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        headers = {k.lower(): v for k, v in request.header_items()}
        payload = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        seen_requests.append((request.full_url, payload["model"], headers))
        return _FakeHTTPResponse(
            _chat_completion_json(
                content="Mocked reply.",
                usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            )
        )

    monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _fake_open)

    # Switch to hosted OpenAI explicitly (mocked transport — zero network call).
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_ALLOW_HOSTED", "true")
    monkeypatch.setenv("LLM_API_KEY", "sk-mocked-only")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    res_openai = llm.generate_chat(_sample_messages())
    assert res_openai.provider == "openai"
    assert res_openai.model == "gpt-4o-mini"
    assert seen_requests[-1][0] == "https://api.openai.com/v1/chat/completions"
    assert seen_requests[-1][2]["authorization"] == "Bearer sk-mocked-only"

    # Switch back to local Ollama — no Authorization header sent.
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:1.5b")
    res_ollama = llm.generate_chat(_sample_messages())
    assert res_ollama.provider == "ollama"
    assert seen_requests[-1][0] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "authorization" not in seen_requests[-1][2]

    # When Ollama is down, NEVER fall back to OpenAI even if hosted is enabled & keyed.
    calls_on_failure = 0

    def _conn_refused(*args: object, **kwargs: object) -> object:
        nonlocal calls_on_failure
        calls_on_failure += 1
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _conn_refused)
    with pytest.raises(llm.LLMUnavailableError, match="ollama"):
        llm.generate_chat(_sample_messages())
    assert calls_on_failure == 1


def test_opener_disables_proxies_and_blocks_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    proxy_handlers = [
        handler
        for handler in llm._NO_PROXY_NO_REDIRECT_OPENER.handlers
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
        for handler in llm._NO_PROXY_NO_REDIRECT_OPENER.handlers
        if isinstance(handler, urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    assert isinstance(redirect_handlers[0], llm._NoRedirectHandler)

    def _redirect_error(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:11434/v1/chat/completions",
            code=302,
            msg="Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _redirect_error)
    with pytest.raises(llm.LLMError, match="redirects are disabled"):
        llm.generate_chat(_sample_messages())


def test_message_and_timeout_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    with pytest.raises(ValueError):
        llm.generate_chat([])
    with pytest.raises(ValueError):
        llm.generate_chat([{"role": "tool", "content": "invalid role"}])
    with pytest.raises(ValueError):
        llm.generate_chat([{"role": "user", "content": "   "}])
    with pytest.raises(ValueError):
        llm.generate_chat(_sample_messages(), timeout=0)

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(llm.LLMError):
        llm.generate_chat(_sample_messages())


def test_http_connection_and_timeout_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)

    for code, expected_exc, match in (
        (401, llm.LLMError, "Authentication failed"),
        (404, llm.LLMUnavailableError, "unavailable"),
        (500, llm.LLMError, "HTTP error 500"),
    ):
        def _http_err(*args: object, _c: int = code, **kwargs: object) -> object:
            raise urllib.error.HTTPError(
                url="http://127.0.0.1:11434/v1/chat/completions",
                code=_c,
                msg="err",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"secret body"),
            )

        monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _http_err)
        with pytest.raises(expected_exc, match=match):
            llm.generate_chat(_sample_messages())

    def _timed_out(*args: object, **kwargs: object) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm._NO_PROXY_NO_REDIRECT_OPENER, "open", _timed_out)
    with pytest.raises(llm.LLMUnavailableError, match="timed out"):
        llm.generate_chat(_sample_messages())


@pytest.mark.parametrize(
    "raw_body",
    [
        "not-json",
        json.dumps(["unexpected", "list"]),
        json.dumps({}),
        json.dumps({"choices": []}),
        json.dumps({"choices": [{"message": "not-a-dict"}]}),
        _chat_completion_json("   "),
    ],
)
def test_rejects_malformed_or_empty_responses(
    raw_body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(
        llm._NO_PROXY_NO_REDIRECT_OPENER,
        "open",
        lambda *args, **kwargs: _FakeHTTPResponse(raw_body),
    )
    with pytest.raises(llm.LLMError):
        llm.generate_chat(_sample_messages())
