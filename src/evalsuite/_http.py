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

#: Largest reply read into memory: JSON from a model API, and a downloaded file (a benchmark's Parquet shard).
MAX_JSON_BYTES = 64 * 2**20
MAX_DOWNLOAD_BYTES = 4 * 2**30

#: Headers that carry credentials; they are dropped when a redirect leaves the original host.
_SECRET_HEADERS = ("authorization", "x-api-key", "api-key", "x-goog-api-key", "proxy-authorization", "cookie")


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to http(s), never from https down to http, and without the credentials when the
    redirect goes to another host (a file CDN must not receive the API key or HF_TOKEN)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        from urllib.parse import urlsplit

        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if new.scheme.lower() not in ("http", "https") or (old.scheme == "https" and new.scheme != "https"):
            raise HTTPStatusError(code, f"refused redirect to {new.scheme}://{new.hostname}")
        out = super().redirect_request(req, fp, code, msg, headers, newurl)
        if out is not None and (new.hostname or "").lower() != (old.hostname or "").lower():
            for k in list(out.headers):
                if k.lower() in _SECRET_HEADERS:
                    del out.headers[k]
            for k in list(out.unredirected_hdrs):
                if k.lower() in _SECRET_HEADERS:
                    del out.unredirected_hdrs[k]
        return out


_OPENER = urllib.request.build_opener(_SafeRedirects)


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


def _read_limited(resp: Any, limit: int) -> bytes:
    declared = resp.headers.get("Content-Length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise HTTPStatusError(413, f"reply of {int(declared):,} bytes is larger than the {limit:,}-byte limit")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(1 << 20)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > limit:
            raise HTTPStatusError(413, f"reply is larger than the {limit:,}-byte limit")
        chunks.append(chunk)


def _open(
    req: urllib.request.Request, timeout: float, limit: Optional[int] = None
) -> tuple[bytes, Mapping[str, str]]:
    try:
        with _OPENER.open(req, timeout=timeout) as resp:  # https / user-given base URL; schemes checked
            return _read_limited(resp, MAX_JSON_BYTES if limit is None else limit), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read(65536) if hasattr(exc, "read") else b""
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
        req.add_unredirected_header(k, v)  # credentials never follow a redirect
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
    return _open(req, timeout, MAX_DOWNLOAD_BYTES)[0]
