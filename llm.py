"""Common chat-completions LLM client for local Ollama and optional OpenAI.

Uses one OpenAI-compatible ``/v1/chat/completions`` request path:
- Defaults to free local Ollama (``LLM_PROVIDER=ollama``, ``qwen2.5:1.5b``).
- Enforces approved loopback hosts, rejects cloud model tags, disables proxies
  and redirects, and never sends API keys to Ollama.
- Supports ``LLM_PROVIDER=openai`` in code, disabled by default; requires
  ``LLM_ALLOW_HOSTED=true``, a non-empty ``LLM_API_KEY``, and the trusted
  ``https://api.openai.com/v1`` endpoint. Never falls back automatically.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 120.0

APPROVED_PROVIDERS: frozenset[str] = frozenset({"ollama", "openai"})
APPROVED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
TRUSTED_OPENAI_HOST = "api.openai.com"
ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes"})


@dataclass(frozen=True)
class ChatResult:
    """Generated chat response text and optional provider token counts."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMError(Exception):
    """Raised when LLM configuration or provider response is invalid or blocked."""


class LLMUnavailableError(LLMError):
    """Raised when the configured LLM endpoint or model cannot be reached."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects so requests and keys cannot leave the target host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "HTTP redirects are disabled for LLM requests.",
            headers,
            fp,
        )


# Disable system proxies (HTTP_PROXY/HTTPS_PROXY) and block all HTTP redirects.
_NO_PROXY_NO_REDIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _validate_base_url(raw_url: str, provider: str) -> str:
    """Validate and normalize provider base URL to ``<origin>/v1``."""
    url = raw_url.strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LLMError("LLM_BASE_URL must be a valid HTTP or HTTPS URL.")
    if parsed.username is not None or parsed.password is not None:
        raise LLMError("LLM_BASE_URL must not contain embedded credentials.")
    if parsed.params or parsed.query or parsed.fragment:
        raise LLMError("LLM_BASE_URL must not include params, query strings, or fragments.")
    if parsed.path not in {"", "/", "/v1", "/v1/"}:
        raise LLMError("LLM_BASE_URL path must be empty or '/v1'.")

    hostname = (parsed.hostname or "").lower()
    if provider == "ollama":
        if hostname not in APPROVED_LOOPBACK_HOSTS:
            raise LLMError(
                f"External LLM host '{hostname or 'unknown'}' is blocked for Ollama. "
                "Only local loopback hosts (127.0.0.1, localhost, ::1) are allowed."
            )
    elif provider == "openai":
        if parsed.scheme != "https" or hostname != TRUSTED_OPENAI_HOST:
            raise LLMError(
                "Hosted OpenAI requests are restricted to https://api.openai.com/v1."
            )

    netloc = parsed.netloc
    return f"{parsed.scheme}://{netloc}/v1"


def _validate_model_name(raw_model: str, provider: str) -> str:
    """Validate model identifier and block cloud/remote tags on local Ollama."""
    model = raw_model.strip()
    if not model:
        raise LLMError("LLM_MODEL must not be empty.")
    lower = model.lower()
    if provider == "ollama" and (
        ":cloud" in lower
        or lower.endswith("-cloud")
        or lower.startswith("http://")
        or lower.startswith("https://")
    ):
        raise LLMError(
            f"Cloud or remote model '{model}' is blocked. Only local Ollama models are allowed."
        )
    return model


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Validate chat messages sequence before sending to the provider."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a non-empty sequence of role/content dicts.")

    validated: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, Mapping):
            raise ValueError("Each message must be a mapping with 'role' and 'content'.")
        role = item.get("role")
        content = item.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(
                f"Invalid message role '{role}'. Expected one of {sorted(ALLOWED_ROLES)}."
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be a non-empty string.")
        validated.append({"role": role, "content": content})
    return validated


def _extract_token_count(usage: object, field: str) -> int | None:
    """Safely extract a non-negative integer token count from provider usage metadata."""
    if not isinstance(usage, Mapping):
        return None
    value = usage.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def get_provider_config(
    timeout: float | None = None,
) -> tuple[str, str, str, str | None, float]:
    """Read and validate ``LLM_*`` environment variables.

    Returns ``(provider, model, base_url, api_key, timeout_seconds)``.
    """
    provider = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in APPROVED_PROVIDERS:
        raise LLMError(
            f"Unsupported LLM_PROVIDER '{provider}'. Expected one of {sorted(APPROVED_PROVIDERS)}."
        )

    if provider == "openai":
        allow_hosted = os.environ.get("LLM_ALLOW_HOSTED", "false").strip().lower()
        if allow_hosted not in TRUTHY_VALUES:
            raise LLMError(
                "Hosted LLM provider 'openai' is disabled. "
                "Set LLM_ALLOW_HOSTED=true explicitly to enable hosted inference."
            )
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if not api_key:
            raise LLMError("LLM_API_KEY is required when LLM_PROVIDER=openai.")
        default_url = DEFAULT_OPENAI_BASE_URL
        default_model = DEFAULT_OPENAI_MODEL
    else:
        # Never forward any configured API key to local Ollama.
        api_key = None
        default_url = DEFAULT_OLLAMA_BASE_URL
        default_model = DEFAULT_OLLAMA_MODEL

    base_url = _validate_base_url(
        os.environ.get("LLM_BASE_URL", default_url), provider=provider
    )
    model = _validate_model_name(
        os.environ.get("LLM_MODEL", default_model), provider=provider
    )

    if timeout is not None:
        request_timeout = float(timeout)
        if request_timeout <= 0:
            raise ValueError("Timeout must be greater than 0.")
    else:
        raw_timeout = os.environ.get("LLM_TIMEOUT_SECONDS", "").strip()
        if not raw_timeout:
            request_timeout = DEFAULT_TIMEOUT_SECONDS
        else:
            try:
                request_timeout = float(raw_timeout)
            except ValueError as exc:
                raise LLMError("LLM_TIMEOUT_SECONDS must be a positive number.") from exc
            if request_timeout <= 0:
                raise LLMError("LLM_TIMEOUT_SECONDS must be greater than 0.")

    return provider, model, base_url, api_key, request_timeout


def generate_chat(
    messages: Sequence[Mapping[str, str]],
    temperature: float = 0.0,
    timeout: float | None = None,
) -> ChatResult:
    """Send chat messages to the configured OpenAI-compatible ``/v1/chat/completions`` API.

    Makes a single bounded HTTP request with no hidden retries and no automatic
    fallback between local and hosted providers.
    """
    validated_messages = _validate_messages(messages)
    provider, model, base_url, api_key, request_timeout = get_provider_config(
        timeout=timeout
    )

    endpoint = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": validated_messages,
        "temperature": temperature,
        "stream": False,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with _NO_PROXY_NO_REDIRECT_OPENER.open(request, timeout=request_timeout) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise LLMError("HTTP redirects are disabled for LLM requests.") from exc
        if exc.code == 404:
            raise LLMUnavailableError(
                f"LLM model '{model}' is unavailable on provider '{provider}'."
            ) from exc
        if exc.code in {401, 403}:
            raise LLMError(
                f"Authentication failed for LLM provider '{provider}' (HTTP {exc.code})."
            ) from exc
        raise LLMError(
            f"LLM provider '{provider}' returned HTTP error {exc.code}."
        ) from exc
    except TimeoutError as exc:
        raise LLMUnavailableError(
            f"LLM request timed out while waiting for '{provider}'."
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LLMUnavailableError(
                f"LLM request timed out while waiting for '{provider}'."
            ) from exc
        raise LLMUnavailableError(
            f"Unable to connect to LLM provider '{provider}'."
        ) from exc
    except Exception as exc:
        raise LLMError("Unexpected error while calling the LLM provider.") from exc

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise LLMError("LLM provider returned invalid JSON.") from exc

    if not isinstance(parsed, dict):
        raise LLMError("LLM provider returned a malformed response object.")

    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise LLMError("LLM provider returned no completion choices.")

    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        raise LLMError("LLM provider returned a malformed message object.")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM provider returned an empty response.")

    usage = parsed.get("usage")
    prompt_tokens = _extract_token_count(usage, "prompt_tokens")
    completion_tokens = _extract_token_count(usage, "completion_tokens")
    total_tokens = _extract_token_count(usage, "total_tokens")

    logger.info(
        "LLM chat completed: provider=%s model=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
        provider,
        model,
        prompt_tokens,
        completion_tokens,
        total_tokens,
    )

    return ChatResult(
        text=content.strip(),
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
