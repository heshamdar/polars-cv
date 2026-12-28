"""The bounds on one remote read: how much it may return.

A server chooses how much it sends and every byte is held in memory, so a
remote read has a cap (`POLARS_CV_MAX_REMOTE_BYTES`, 1 GiB unless set). It
is enforced where every surface fetches, so each is swept here. The idle
timeout beside it is tested in Rust (`cloud.rs`), where it can be short.
"""

from __future__ import annotations

import http.server
import io
import threading

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import CloudOptions

from .conftest import plugin_required
from .test_path_sandbox import _SURFACES

VAR = "POLARS_CV_MAX_REMOTE_BYTES"


@pytest.fixture(scope="module")
def image_server():
    """Serves one PNG at `/sized` (with a Content-Length) and at `/unsized`
    (none: the body ends when the connection does). Yields the base URL and
    the PNG's length."""
    buf = io.BytesIO()
    noise = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(noise).save(buf, format="PNG")
    body = buf.getvalue()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            if self.path == "/sized":
                self.send_header("Content-Length", str(len(body)))
            else:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", len(body)
    srv.shutdown()


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize("path", ["/sized", "/unsized"])
def test_a_body_past_the_cap_is_refused(
    image_server, surface, path, monkeypatch
) -> None:
    """Over the cap the row fails, whether or not the server declared a size;
    at the cap it reads."""
    base, size = image_server
    read = _SURFACES[surface]
    monkeypatch.setenv(VAR, str(size - 1))
    assert read([base + path], allowed_roots=["*"])[0] is None
    monkeypatch.setenv(VAR, str(size))
    assert read([base + path], allowed_roots=["*"])[0] is not None
    monkeypatch.delenv(VAR)
    assert read([base + path], allowed_roots=["*"])[0] is not None


@plugin_required
def test_the_refusal_names_the_limit_and_the_variable(
    image_server, monkeypatch
) -> None:
    base, size = image_server
    lf = pl.LazyFrame({"p": [base + "/sized"]})
    read = pl.col("p").cv.read_bytes(allowed_roots=["*"])
    monkeypatch.setenv(VAR, "100")
    with pytest.raises(pl.exceptions.ComputeError) as excinfo:
        lf.select(b=read).collect()
    assert "100-byte limit" in str(excinfo.value)
    assert VAR in str(excinfo.value)
    # A limit that is not a byte count is an error, not the default.
    monkeypatch.setenv(VAR, "1GB")
    with pytest.raises(pl.exceptions.ComputeError, match=VAR):
        lf.select(b=read).collect()


@plugin_required
@pytest.mark.parametrize("spelling", ["yes", "1", "on", ""])
def test_anonymous_is_a_bool_and_no_other_spelling(spelling) -> None:
    """`anonymous` given as text is `true`/`false` or an error. Any other
    spelling once read as `False`: signed requests, and no word about it."""
    from polars_cv._types import normalize_cloud_options

    with pytest.raises(ValueError, match="anonymous"):
        normalize_cloud_options({"anonymous": spelling})
    # Past the Python coercion, the plugin refuses the same.
    lf = pl.LazyFrame({"p": ["s3://bucket/key.png"]})
    with pytest.raises(pl.exceptions.ComputeError, match="anonymous"):
        lf.select(
            b=pl.col("p").cv.read_bytes(
                cloud_options=CloudOptions(anonymous=spelling),  # type: ignore[arg-type]
                allowed_roots=["*"],
            )
        ).collect()


def test_anonymous_text_is_read_case_insensitively() -> None:
    from polars_cv._types import normalize_cloud_options

    assert normalize_cloud_options({"anonymous": "True"}).anonymous is True
    assert normalize_cloud_options({"anonymous": "false"}).anonymous is False
    assert normalize_cloud_options({"anonymous": True}).anonymous is True
