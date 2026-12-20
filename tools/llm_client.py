"""FreeLLMAPI Chat Completions client used by the planner."""

import json
import os
import re
import time
from pathlib import Path

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:31415/v1"
DEFAULT_MODEL = "auto"
MAX_ATTEMPTS = 3
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class LLMError(RuntimeError):
    """The configured language model could not complete a request."""

    def __init__(self, message, *, status_code=None, response_body=None):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


def _sanitized_error_body(response, key):
    """Keep diagnostic error fields while removing credential values."""
    try:
        body = response.json()
    except ValueError:
        return "[non-JSON response omitted]"
    if not isinstance(body, dict):
        return "[unexpected response body omitted]"
    error = body.get("error", body)
    if isinstance(error, dict):
        error = {name: error[name] for name in ("message", "type", "code") if name in error}
    elif not isinstance(error, str):
        return "[response body omitted]"
    def clean(value):
        if not isinstance(value, str):
            return value if isinstance(value, (int, float, bool)) or value is None else "[omitted]"
        value = value.replace(key, "[redacted]")
        value = re.sub(r"(?i)bearer\s+[^\s\"'\\]+", "Bearer [redacted]", value)
        return re.sub(r"\b(?:sk|gsk|freellmapi)-[A-Za-z0-9_-]+", "[redacted]", value, flags=re.IGNORECASE)

    sanitized = {name: clean(value) for name, value in error.items()} if isinstance(error, dict) else clean(error)
    return json.dumps(sanitized, ensure_ascii=True)[:1000]


def _http_error(response, key, message):
    body = _sanitized_error_body(response, key)
    return LLMError(
        f"{message} (HTTP {response.status_code}): {body}",
        status_code=response.status_code,
        response_body=body,
    )


def _configuration():
    if ENV_FILE.is_file():
        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise LLMError("Reading .env requires python-dotenv. Set environment variables instead.") from exc
        load_dotenv(ENV_FILE, override=False)
    provider = os.environ.get("LLM_PROVIDER", "freellmapi")
    if provider.lower() != "freellmapi":
        raise LLMError("LLM_PROVIDER must be freellmapi.")
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    key = os.environ.get("FREELLMAPI_API_KEY")
    if not base_url or not model:
        raise LLMError("Set LLM_BASE_URL and LLM_MODEL to nonempty values.")
    if not key:
        raise LLMError("Set FREELLMAPI_API_KEY in the environment or project .env file.")
    return base_url, model, key


def ask_llm(prompt: str, system: str | None = None, temperature: float = 0.2, reasoning_effort: str = "low") -> str:
    """Request a non-streaming completion. The legacy reasoning argument is retained for callers."""
    base_url, model, key = _configuration()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
        except requests.RequestException as exc:
            if attempt == MAX_ATTEMPTS:
                raise LLMError("Cannot reach FreeLLMAPI. Check the gateway address and whether it is running.") from exc
            time.sleep(2 * attempt)
            continue
        if response.status_code in RETRYABLE_STATUS and attempt < MAX_ATTEMPTS:
            time.sleep(_retry_delay(response, attempt))
            continue
        if response.status_code in (401, 403):
            raise _http_error(response, key, "FreeLLMAPI rejected the credential")
        if response.status_code in (400, 404, 422):
            raise _http_error(response, key, "FreeLLMAPI rejected the request. Check LLM_BASE_URL and LLM_MODEL")
        if response.status_code != 200:
            raise _http_error(response, key, "FreeLLMAPI returned an error")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("FreeLLMAPI returned an unexpected completion format.") from exc
        if isinstance(content, str) and content.strip():
            return content
        if attempt == MAX_ATTEMPTS:
            raise LLMError("FreeLLMAPI returned an empty completion.")
    raise LLMError("FreeLLMAPI did not return a completion.")


def _retry_delay(response, attempt: int) -> float:
    try:
        return max(0.0, min(float(response.headers.get("retry-after", "")), 20.0))
    except (ValueError, TypeError):
        return 2.0 * attempt
