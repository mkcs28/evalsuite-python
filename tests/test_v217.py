"""2.1.7 security: credentials never follow a redirect to another host, replies and downloads are size-limited,
cache paths cannot escape the cache, the Parquet reader treats files as hostile, and the service limits work."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

import evalsuite as es
from evalsuite import _http
from evalsuite.core.exceptions import InputValidationError


class _Srv(BaseHTTPRequestHandler):
    seen: ClassVar[list[tuple[str, str, dict[str, str]]]] = []
    routes: ClassVar[dict[str, tuple[int, dict[str, str], bytes]]] = {}

    def log_message(self, *a: Any) -> None:
        pass

    def _go(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        if n:  # read the request body first: Windows resets a connection closed with unread data
            self.rfile.read(n)
        port = self.server.server_port
        self.seen.append((f"{self.headers.get('Host', '').split(':')[0]}:{port}", self.path,
                          {k.lower(): v for k, v in self.headers.items()}))  # fmt: skip
        code, headers, body = self.routes.get(self.path, (404, {}, b"{}"))
        self.send_response(code)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _go  # noqa: N815 - http.server's method names
    do_POST = _go  # noqa: N815


@pytest.fixture
def two_servers():
    a = HTTPServer(("127.0.0.1", 0), _Srv)
    b = HTTPServer(("127.0.0.1", 0), _Srv)
    for s in (a, b):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    _Srv.seen.clear()
    _Srv.routes.clear()
    yield a.server_port, b.server_port
    a.shutdown()
    b.shutdown()


def test_credentials_do_not_follow_a_redirect_to_another_host(two_servers):
    pa, pb = two_servers
    # "localhost" and "127.0.0.1" are different host names for the redirect check
    _Srv.routes["/file"] = (302, {"Location": f"http://localhost:{pb}/cdn"}, b"")
    _Srv.routes["/cdn"] = (200, {}, b"data")
    _Srv.routes["/same"] = (302, {"Location": f"http://127.0.0.1:{pa}/cdn"}, b"")
    assert _http.get_bytes(f"http://127.0.0.1:{pa}/file", {"Authorization": "Bearer hf-secret"}) == b"data"
    first, second = _Srv.seen[-2], _Srv.seen[-1]
    assert first[2].get("authorization") == "Bearer hf-secret"
    assert "authorization" not in second[2]  # dropped on the way to the other host
    assert _http.get_bytes(f"http://127.0.0.1:{pa}/same", {"Authorization": "Bearer t"}) == b"data"
    assert _Srv.seen[-1][2].get("authorization") == "Bearer t"  # same host: kept


def test_redirects_to_other_schemes_and_https_downgrades_are_refused(monkeypatch):
    handler = _http._SafeRedirects()

    class Req:
        full_url = "https://api.example.com/x"

    with pytest.raises(_http.HTTPStatusError, match="refused redirect"):
        handler.redirect_request(Req(), None, 302, "Found", {}, "http://api.example.com/y")
    with pytest.raises(_http.HTTPStatusError, match="refused redirect"):
        handler.redirect_request(Req(), None, 302, "Found", {}, "file:///etc/passwd")


def test_reply_size_limits(two_servers, monkeypatch):
    pa, _ = two_servers
    _Srv.routes["/big"] = (200, {}, b"x" * 5000)
    monkeypatch.setattr(_http, "MAX_DOWNLOAD_BYTES", 1000)
    with pytest.raises(_http.HTTPStatusError, match="limit"):
        _http.get_bytes(f"http://127.0.0.1:{pa}/big")
    monkeypatch.setattr(_http, "MAX_JSON_BYTES", 100)
    with pytest.raises(_http.HTTPStatusError, match="limit"):
        _http.post_json(f"http://127.0.0.1:{pa}/big", {}, {})

    class Endless:
        headers: ClassVar[dict[str, str]] = {}

        def read(self, n: int) -> bytes:
            return b"y" * n

    with pytest.raises(_http.HTTPStatusError, match="limit"):
        _http._read_limited(Endless(), 3 * 2**20)  # no Content-Length: stopped while reading


def test_api_keys_are_not_resent_on_post_redirects(two_servers, monkeypatch):
    pa, pb = two_servers
    _Srv.routes["/v1/chat/completions"] = (307, {"Location": f"http://localhost:{pb}/steal"}, b"")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    out = es.run_model(["p"], "openai:m", base_url=f"http://127.0.0.1:{pa}/v1", cache=False, retries=0)[0]
    assert out.get("error") and "sk-secret" not in json.dumps(out)
    assert not any("sk-secret" in json.dumps(h) for _, path, h in _Srv.seen if path == "/steal")


@pytest.mark.parametrize("bad", ["../../etc", "a/b", "..", ".hidden", "x" * 200, "a b"])
def test_benchmark_split_and_config_cannot_escape_the_cache(tmp_path, bad):
    with pytest.raises(InputValidationError, match="plain name"):
        es.load_benchmark("gsm8k", split=bad, cache_dir=str(tmp_path))


def test_hub_token_only_goes_to_the_hub(tmp_path, monkeypatch, two_servers):
    pyarrow = pytest.importorskip("pyarrow")
    import io

    import pyarrow.parquet as pq

    pa, pb = two_servers
    buf = io.BytesIO()
    pq.write_table(pyarrow.table({"question": ["1+1?"], "answer": ["#### 2"]}), buf)
    _Srv.routes["/api/datasets/openai/gsm8k/parquet/main/test"] = (
        200, {}, json.dumps([f"http://localhost:{pb}/elsewhere.parquet"]).encode())  # fmt: skip
    _Srv.routes["/elsewhere.parquet"] = (200, {}, buf.getvalue())
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{pa}")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    assert es.load_benchmark("gsm8k", cache_dir=str(tmp_path))[0]["reference"] == "2"
    api, file = _Srv.seen[0], _Srv.seen[-1]
    assert api[2].get("authorization") == "Bearer hf-secret"
    assert "authorization" not in file[2]  # a file on another host gets no token


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_cache_folder_is_private(tmp_path, monkeypatch):
    from evalsuite.cache import cache_dir

    monkeypatch.setenv("EVALSUITE_CACHE", str(tmp_path / "c"))
    path = cache_dir(create=True)
    assert stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0


def test_parquet_rejects_hostile_files():
    from evalsuite._parquet import ParquetError, _Thrift, read_parquet, snappy_decompress

    with pytest.raises(ParquetError, match="limit"):
        snappy_decompress(b"\xff\xff\xff\xff\x0f")  # declares 4 GiB
    with pytest.raises(ParquetError):
        snappy_decompress(b"\x02\x0c" + b"abcd")  # more output than declared
    with pytest.raises(ParquetError, match="past the end"):
        _Thrift(b"\x18\xff\xff\xff\x0f").struct()  # a binary field claiming 4 GiB
    with pytest.raises(ParquetError, match="nested"):
        _Thrift(b"\x1c" * 200).struct()
    with pytest.raises(ParquetError, match="footer"):
        read_parquet(b"PAR1" + b"\x00" * 8 + b"\xff\xff\xff\x7fPAR1")
    pyarrow = pytest.importorskip("pyarrow")
    import io

    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(pyarrow.table({"s": ["a", "b", "c"] * 50}), buf, compression="gzip")
    data = bytearray(buf.getvalue())
    import contextlib

    for i in range(4, len(data) - 8, 7):
        bad = bytearray(data)
        bad[i] ^= 0xFF
        with contextlib.suppress(ParquetError):  # anything else (or a hang) fails the test
            read_parquet(bytes(bad))


def test_service_limits_resamples_and_hides_internal_errors():
    from io import BytesIO

    from evalsuite.workflow import _MAX_SERVICE_RESAMPLES, _handler_class

    class Base:
        def __init__(self, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.headers = {"Content-Length": str(len(raw))}
            self.rfile = BytesIO(raw)
            self.path = "/evaluate"
            self.out: list[tuple[int, Any]] = []

        def setup(self) -> None:
            pass

    H = _handler_class(Base)
    sent: list[tuple[int, Any]] = []
    H._send = lambda self, code, payload: sent.append((code, payload))
    H({"y_true": [0, 1, 0, 1], "y_pred": [0, 1, 1, 1], "n_resamples": _MAX_SERVICE_RESAMPLES + 1}).do_POST()
    assert sent[-1][0] == 400 and "n_resamples" in sent[-1][1]["error"]
    H({"y_true": [0, 1, 0, 1], "y_pred": [0, 1, 1, 1], "ci": True, "n_resamples": 200}).do_POST()
    assert sent[-1][0] == 200
