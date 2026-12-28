"""
Tests for remote file_path prefetching and cloud_options round-trip.

Remote `file_path` sources are fetched concurrently before the row loop
(per batch); these tests exercise that path hermetically with a local HTTP
server — no external network. The cloud_options round-trip test checks the
fix for the known gap where the source's serialization dropped credentials.
"""

from __future__ import annotations

import http.server
import io
import json
import threading

import numpy as np
import polars as pl
import pytest

from polars_cv import CloudOptions, Pipeline, numpy_from_struct
from tests._eager import eager_call
from tests._plan_view import source_of
from tests.conftest import plugin_required


def _png(width: int, height: int, value: int) -> bytes:
    from PIL import Image

    arr = np.full((height, width, 3), value, dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def http_image_server():
    """A local HTTP server serving deterministic PNGs at /img/<n>.png."""
    images = {f"/img/{i}.png": _png(4 + i, 4 + i, 50 + i) for i in range(8)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            body = images.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence per-request logging
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base
    server.shutdown()


class TestCloudOptionsRoundTrip:
    def test_cloud_options_serialized_into_graph_json(self) -> None:
        opts = CloudOptions(aws_region="eu-west-1", aws_access_key_id="AKID")
        pipe = Pipeline().source("file_path", cloud_options=opts).grayscale()
        spec = json.loads(pipe._to_json())
        assert spec["source"]["cloud_options"] == {
            "aws_region": "eu-west-1",
            "aws_access_key_id": "AKID",
        }

    def test_cloud_options_survive_graph_pipeline(self) -> None:
        # Through the full PipelineGraph serialization (the path the plugin
        # actually receives), not just the single-pipeline spec.
        from polars_cv._graph import PipelineGraph

        opts = CloudOptions(aws_region="eu-west-1", anonymous=True)
        pipe = Pipeline().source("file_path", cloud_options=opts).grayscale()
        graph = PipelineGraph()
        graph.add_node("n0", pipe, column=pl.col("paths"))
        graph.set_output("n0", "tensor")
        spec = json.loads(graph._to_json())
        assert spec["nodes"]["n0"]["input"]["decode"]["source"]["cloud_options"] == {
            "aws_region": "eu-west-1",
            "anonymous": "true",
        }

    def test_storage_options_passthrough_serialized(self) -> None:
        opts = CloudOptions(
            storage_options={
                "google_application_credentials": "/adc.json",
                "google_service_account_key": '{"type": "service_account"}',
            }
        )
        pipe = Pipeline().source("file_path", cloud_options=opts).grayscale()
        spec = json.loads(pipe._to_json())
        assert spec["source"]["cloud_options"] == {
            "google_application_credentials": "/adc.json",
            "google_service_account_key": '{"type": "service_account"}',
        }

    def test_gcs_bearer_token_maps_to_reserved_key(self) -> None:
        opts = CloudOptions(gcs_bearer_token="ya29.token")
        pipe = Pipeline().source("file_path", cloud_options=opts).grayscale()
        spec = json.loads(pipe._to_json())
        assert spec["source"]["cloud_options"] == {"bearer_token": "ya29.token"}

    def test_token_command_maps_to_reserved_key(self) -> None:
        # The wire map carries strings only, so the argument vector rides as
        # its JSON encoding (which Rust parses back and refuses anything else).
        opts = CloudOptions(token_command=["my-broker", "get-token", "a;b $(x)"])
        pipe = Pipeline().source("file_path", cloud_options=opts).grayscale()
        spec = json.loads(pipe._to_json())
        assert spec["source"]["cloud_options"] == {
            "token_command": '["my-broker", "get-token", "a;b $(x)"]'
        }

    @pytest.mark.parametrize(
        "value",
        ["my-broker get-token", "", b"my-broker", 3, ["a", 1], [], [""], ["  ", "x"]],
    )
    def test_token_command_must_be_a_nonempty_argument_vector(
        self, value: object
    ) -> None:
        with pytest.raises((TypeError, ValueError), match="token_command"):
            CloudOptions(token_command=value)  # type: ignore[arg-type]

    def test_a_shell_string_is_refused_with_the_list_form(self) -> None:
        with pytest.raises(TypeError) as err:
            CloudOptions(token_command="gcloud auth print-access-token")
        message = str(err.value)
        assert '["gcloud", "auth", "print-access-token"]' in message
        assert "Shell evaluation" in message and "removed" in message

    def test_a_shell_string_in_a_dict_is_refused_too(self) -> None:
        with pytest.raises(TypeError, match="Shell evaluation"):
            Pipeline().source("file_path", cloud_options={"token_command": "a b"})

    def test_storage_options_cannot_smuggle_a_token_command(self) -> None:
        with pytest.raises(ValueError, match="token_command"):
            CloudOptions(storage_options={"token_command": "a b"})

    def test_storage_options_override_named_fields(self) -> None:
        # storage_options wins over a colliding named field.
        opts = CloudOptions(
            aws_region="eu-west-1", storage_options={"aws_region": "us-east-1"}
        )
        assert opts.to_dict()["aws_region"] == "us-east-1"

    def test_dict_unknown_keys_route_to_storage_options(self) -> None:
        # A plain dict with non-field keys must not raise; unknown keys flow
        # through to object_store as pass-through storage options.
        pipe = Pipeline().source(
            "file_path",
            cloud_options={
                "google_application_credentials": "/adc.json",
                "anonymous": "true",
            },
        )
        spec = json.loads(pipe._to_json())
        assert spec["source"]["cloud_options"] == {
            "google_application_credentials": "/adc.json",
            "anonymous": "true",
        }

    def test_repr_masks_sensitive_and_passthrough(self) -> None:
        opts = CloudOptions(
            gcs_bearer_token="ya29.secret",
            aws_secret_access_key="shh",
            storage_options={"google_service_account_key": '{"private_key": "x"}'},
        )
        text = repr(opts)
        assert "ya29.secret" not in text
        assert "shh" not in text
        assert "private_key" not in text
        # Key names are still visible for debuggability.
        assert "gcs_bearer_token='***'" in text
        assert "google_service_account_key" in text

    def test_cloud_options_on_non_path_source_is_rejected(self) -> None:
        """Credentials for a source that never opens a path are an error.

        This warned until source-parameter applicability became one check (now
        the typed source formats, `src/formats/source.rs`). A warning is the wrong shape for it: the
        pipeline it describes cannot be fixed by reading the warning and
        carrying on — the credentials do nothing, whatever the caller intended
        them for — and warnings are routinely filtered out of a query's output
        entirely.
        """
        opts = CloudOptions(aws_region="eu-west-1")
        with pytest.raises(ValueError, match="'cloud_options' does not apply"):
            Pipeline().source("image_bytes", cloud_options=opts)

    def test_cloud_options_still_apply_to_an_auto_source(self) -> None:
        """`auto` resolves to `file_path` for a String column, so it reads them."""
        opts = CloudOptions(aws_region="eu-west-1")
        pipe = Pipeline().source("auto", cloud_options=opts)
        assert source_of(pipe) is not None
        assert source_of(pipe).cloud_options == opts


@plugin_required
class TestRemotePrefetch:
    def test_http_sources_through_prefetch(self, http_image_server: str) -> None:
        urls = [f"{http_image_server}/img/{i}.png" for i in range(8)]
        lf = pl.LazyFrame({"paths": urls})
        pipe = Pipeline().source("file_path", allowed_roots=["*"]).grayscale()
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        for i in range(8):
            arr = numpy_from_struct(out["out"][i])
            assert arr.shape == (4 + i, 4 + i, 1)

    def test_duplicate_urls_fetched_once_results_consistent(
        self, http_image_server: str
    ) -> None:
        url = f"{http_image_server}/img/3.png"
        df = pl.DataFrame({"paths": [url] * 20})
        pipe = Pipeline().source("file_path", allowed_roots=["*"])
        with eager_call("a call fetches a path once: here all rows are one call"):
            out = df.with_columns(out=pl.col("paths").cv.pipe(pipe).sink("tensor"))
        ref = numpy_from_struct(out["out"][0])
        for i in range(20):
            np.testing.assert_array_equal(numpy_from_struct(out["out"][i]), ref)

    def test_failing_url_respects_source_on_error_null(
        self, http_image_server: str
    ) -> None:
        good = f"{http_image_server}/img/1.png"
        missing = f"{http_image_server}/img/does-not-exist.png"
        lf = pl.LazyFrame({"paths": [good, missing, good]})
        pipe = (
            Pipeline()
            .source("file_path", on_error="null", allowed_roots=["*"])
            .grayscale()
        )
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        assert out["out"][0]["data"] is not None
        assert out["out"][1] is None
        assert out["out"][2]["data"] is not None

    def test_failing_url_raises_by_default(self, http_image_server: str) -> None:
        lf = pl.LazyFrame({"paths": [f"{http_image_server}/img/nope.png"]})
        pipe = Pipeline().source("file_path", allowed_roots=["*"])
        with pytest.raises(pl.exceptions.ComputeError, match="remote file"):
            lf.with_columns(out=pl.col("paths").cv.pipe(pipe).sink("tensor")).collect()

    def test_mixed_local_and_remote_paths(
        self, http_image_server: str, tmp_path
    ) -> None:
        local = tmp_path / "local.png"
        local.write_bytes(_png(6, 6, 200))
        lf = pl.LazyFrame({"paths": [str(local), f"{http_image_server}/img/2.png"]})
        pipe = (
            Pipeline()
            .source("file_path", allowed_roots=[str(tmp_path), http_image_server])
            .grayscale()
        )
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["out"][0]).shape == (6, 6, 1)
        assert numpy_from_struct(out["out"][1]).shape == (6, 6, 1)

    def test_streaming_engine_prefetches_per_morsel(
        self, http_image_server: str
    ) -> None:
        urls = [f"{http_image_server}/img/{i % 8}.png" for i in range(64)]
        df = pl.DataFrame({"paths": urls})
        pipe = Pipeline().source("file_path", allowed_roots=["*"]).grayscale()
        out = (
            df.lazy()
            .with_columns(out=pl.col("paths").cv.pipe(pipe).sink("tensor"))
            .collect(engine="streaming")
        )
        for i in (0, 31, 63):
            expected = 4 + (i % 8)
            assert numpy_from_struct(out["out"][i]).shape == (expected, expected, 1)


@plugin_required
class TestLocalFileUrls:
    """`file://` URLs are documented as a supported file_path scheme; the
    executor's local branch must strip the scheme rather than handing the
    whole URL to the filesystem (which fails with 'No such file')."""

    def test_file_scheme_url_decodes(self, tmp_path) -> None:
        local = tmp_path / "img.png"
        local.write_bytes(_png(6, 4, 77))
        lf = pl.LazyFrame({"paths": [f"file://{local}"]})
        pipe = Pipeline().source("file_path", allowed_roots=[str(tmp_path)]).grayscale()
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["out"][0]).shape == (4, 6, 1)

    def test_bare_local_path_still_works(self, tmp_path) -> None:
        local = tmp_path / "img.png"
        local.write_bytes(_png(6, 4, 77))
        lf = pl.LazyFrame({"paths": [str(local)]})
        pipe = Pipeline().source("file_path", allowed_roots=[str(tmp_path)]).grayscale()
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["out"][0]).shape == (4, 6, 1)
