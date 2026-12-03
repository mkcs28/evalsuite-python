"""Minimal JSON-over-HTTPS client on the standard library (``urllib``), used to call model providers and to
download benchmark files without third-party SDKs.

Errors keep what the retry policy in ``llm_eval`` needs: ``status_code`` and ``response.headers`` (for
``Retry-After``). API keys are passed in by the caller from environment variables and are never logged or put in
error messages.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, Optional

__all__ = ["HTTPStatusError", "get_bytes", "post_json"]

USER_AGENT = "evalsuite-python"


class HTTPStatusError(Exception):
    """A non-2xx HTTP response. ``status_code`` and ``response.headers`` mirror the provider SDKs' errors."""

    def __init__(self, status_code: int, message: str, headers: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.response = SimpleNamespace(
            status_code=status_code, headers={k.lower(): v for k, v in (headers or {}).items()}
        )


def _error_message(body: bytes) -> str:
    """The provider's own error text (OpenAI / Anthropic / Gemini all nest it under ``error.message``)."""
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return body.decode("utf-8", "replace")[:300]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err)[:300]
    return str(err or data)[:300]


def _checked(url: str) -> str:
    """Only http(s): urllib would also open file: and other schemes, which a URL from a config must not reach."""
    if not url.lower().startswith(("https://", "http://")):
        from .core.exceptions import InputValidationError

        raise InputValidationError(f"Only http(s) URLs are allowed; got {url.split(':', 1)[0]!r}.")
    return url


def _open(req: urllib.request.Request, timeout: float) -> tuple[bytes, Mapping[str, str]]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https / user-given base URL
            return resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read() if hasattr(exc, "read") else b""
        raise HTTPStatusError(
            exc.code, _error_message(body), dict(exc.headers.items()) if exc.headers else {}
        ) from None


def post_json(url: str, body: Mapping[str, Any], headers: Mapping[str, str], *, timeout: float = 600.0) -> Any:
    """POST ``body`` as JSON and return the decoded JSON reply."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(_checked(url), data=data, method="POST")  # noqa: S310 - scheme checked
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", USER_AGENT)
    for k, v in headers.items():
        req.add_header(k, v)
    raw, _ = _open(req, timeout)
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise HTTPStatusError(502, f"response is not JSON: {raw[:120]!r}") from exc


def get_bytes(url: str, headers: Optional[Mapping[str, str]] = None, *, timeout: float = 600.0) -> bytes:
    """GET ``url`` (following redirects) and return the body."""
    req = urllib.request.Request(_checked(url), method="GET")  # noqa: S310 - scheme checked
    req.add_header("User-Agent", USER_AGENT)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    return _open(req, timeout)[0]
