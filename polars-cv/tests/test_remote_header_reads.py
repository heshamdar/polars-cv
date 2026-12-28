"""Header-only metadata over a remote path reads a prefix, not the object.

``.cv.image_info()`` (and ``width``/``height``/...) on a remote path used to
fetch the whole object to read a header of a few hundred bytes. It now asks
for the first 64 KiB, as a local file is read, and only fetches more when the
header is not in it (a JPEG behind a large comment). A server that ignores
``Range`` and sends the whole body still works.
"""

from __future__ import annotations

import http.server
import io
import threading

import numpy as np
import polars as pl
import pytest
from PIL import Image

import polars_cv  # noqa: F401

from .conftest import make_webp_tagged_at, plugin_required

pytestmark = plugin_required

PREFIX = 64 * 1024


def _noise(fmt: str, **options) -> bytes:
    """600x500 pixels, which no format stores in a few prefixes."""
    arr = np.random.default_rng(0).integers(0, 256, (500, 600, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt, **options)
    return buf.getvalue()


def _jpeg_behind_a_comment(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, "JPEG", comment=b"x" * 60_000)
    body = buf.getvalue()
    # A second comment segment, so the frame header sits past the prefix.
    com = b"\xff\xfe" + (60_002).to_bytes(2, "big") + b"y" * 60_000
    return body[:2] + com + body[2:]


@pytest.fixture(scope="module")
def server():
    files = {
        "/big.png": _noise("PNG", compress_level=0),
        # With a profile it has WebP's extended layout: chunks behind the pixels.
        "/big.webp": _noise("WEBP", lossless=True, icc_profile=b"profile"),
        "/big.ppm": _noise("PPM"),
        "/big.bmp": _noise("BMP"),
        "/big.tiff": _noise("TIFF"),
        # Its picture begins so late that the decoder reads ahead to the prefix's end.
        "/big.gif": _noise("GIF", comment=b"c" * 60_000),
        "/late.jpg": _jpeg_behind_a_comment(33, 21),
        # The prefix ends within its EXIF chunk.
        "/tagged.webp": make_webp_tagged_at(PREFIX - 20),
        # These end within it themselves, in the first and in the second read.
        "/cut.webp": make_webp_tagged_at(PREFIX // 2)[:-10],
        "/late-cut.webp": make_webp_tagged_at(2 * PREFIX)[:-10],
        # No image header anywhere, and longer than the prefix.
        "/junk.bin": bytes(3 * PREFIX),
        # Empty: no first byte for a range to start at.
        "/empty.bin": b"",
    }
    log: list[tuple[str, str | None, int]] = []
    honour_range = {"on": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = files[self.path]
            rng = self.headers.get("Range")
            if rng and honour_range["on"] and not body:
                # RFC 9110: a range no byte of the representation satisfies.
                log.append((self.path, rng, 416))
                self.send_response(416)
                self.send_header("Content-Range", "bytes */0")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if rng and honour_range["on"]:
                start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
                part = body[start : end + 1]
                self.send_response(206)
                self.send_header(
                    "Content-Range",
                    f"bytes {start}-{start + len(part) - 1}/{len(body)}",
                )
            else:
                part = body
                self.send_response(200)
            # Logged before the body is sent: the client may return (and the
            # test assert) as soon as the last byte arrives.
            log.append((self.path, rng, len(part)))
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", files, log, honour_range
    srv.shutdown()


def _info(url: str) -> dict:
    return (
        pl.LazyFrame({"p": [url]})
        .select(pl.col("p").cv.image_info(allowed_roots=["*"]))
        .collect()
        .item()
    )


@pytest.mark.parametrize(
    "name", [f"/big.{f}" for f in "png webp ppm bmp tiff gif".split()]
)
def test_a_remote_header_reads_a_prefix(server, name: str) -> None:
    base, files, log, _ = server
    log.clear()
    assert _info(f"{base}{name}")["width"] == 600
    assert len(files[name]) > 4 * PREFIX
    assert log == [(name, f"bytes=0-{PREFIX - 1}", PREFIX)]


def test_a_header_past_the_prefix_reads_the_rest(server) -> None:
    base, _, log, _ = server
    log.clear()
    info = _info(f"{base}/late.jpg")
    assert (info["width"], info["height"]) == (33, 21)
    assert len(log) == 2, log
    assert log[0][1] == f"bytes=0-{PREFIX - 1}"


def test_a_tag_that_the_prefix_cuts_reads_the_rest(server) -> None:
    base, _, log, _ = server
    log.clear()
    assert _info(f"{base}/tagged.webp")["orientation"] == 6
    assert [entry[1] for entry in log] == [f"bytes=0-{PREFIX - 1}", None]


@pytest.mark.parametrize("name", ["/cut.webp", "/late-cut.webp"])
def test_an_object_read_to_its_end_is_parsed_as_all_of_it(server, name: str) -> None:
    """There is no more to read, so what its header says is the answer."""
    base, files, _, _ = server
    lf = pl.LazyFrame({"b": [files[name]]})
    from_bytes = lf.select(pl.col("b").cv.image_info()).collect().item()
    assert (from_bytes["width"], from_bytes["orientation"]) == (24, None)
    assert _info(f"{base}{name}") == from_bytes


def test_a_server_that_ignores_range_still_answers(server) -> None:
    base, files, log, honour = server
    honour["on"] = False
    try:
        log.clear()
        assert _info(f"{base}/big.png")["height"] == 500
        assert log[0][2] == len(files["/big.png"])
    finally:
        honour["on"] = True


def test_an_object_that_is_no_image_is_not_read_to_its_end(server) -> None:
    """Its first bytes tell, and it may be a video of gigabytes."""
    base, _, log, _ = server
    log.clear()
    assert _info(f"{base}/junk.bin") is None
    assert log == [("/junk.bin", f"bytes=0-{PREFIX - 1}", PREFIX)]


def test_a_whole_body_is_not_fetched_twice(server) -> None:
    """A server that ignores ``Range`` sent the whole object already: with
    no header in it there is nothing more to read."""
    base, files, log, honour = server
    honour["on"] = False
    try:
        log.clear()
        assert _info(f"{base}/junk.bin") is None
        assert log == [("/junk.bin", f"bytes=0-{PREFIX - 1}", len(files["/junk.bin"]))]
    finally:
        honour["on"] = True


def test_a_pipeline_still_reads_the_whole_object(server) -> None:
    base, files, log, _ = server
    log.clear()
    pipe = polars_cv.Pipeline().source("file_path", allowed_roots=["*"])
    out = (
        pl.LazyFrame({"p": [f"{base}/big.png"]})
        .select(pl.col("p").cv.pipe(pipe).sink("tensor"))
        .collect()
    )
    assert polars_cv.numpy_from_struct(out.item()).shape == (500, 600, 3)
    assert log == [("/big.png", None, len(files["/big.png"]))]


def test_an_empty_object_reads_as_no_header(server) -> None:
    """An empty remote object has no first byte, so a ranged read of it is
    refused (HTTP 416, S3's ``InvalidRange``). That is not the object being
    unreadable: it is read whole, and has no header, as an empty local file
    has none."""
    base, _, log, _ = server
    log.clear()
    assert _info(f"{base}/empty.bin") is None
    assert log == [
        ("/empty.bin", f"bytes=0-{PREFIX - 1}", 416),
        ("/empty.bin", None, 0),
    ]
