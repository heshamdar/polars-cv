"""Header-only metadata from path columns, and ``.cv.image_info()``.

``.cv.width()`` and friends took only binary columns, so a path column meant
``.cv.read_bytes()`` first — the whole file read to look at its header. They
now take a path column directly: a local file is read only as far as its
header needs, through the same ``fetch`` stage (and ``allowed_roots`` sandbox)
as every other path read.
"""

from __future__ import annotations

import io

import polars as pl
import pytest
from PIL import Image

from ._eager import eager_call
from .conftest import make_rect_png, plugin_required


def _jpeg_with_a_late_header(width: int, height: int) -> bytes:
    """A JPEG whose frame header (SOF) sits past the first 64 KiB, behind
    three large comment segments, so a fixed-size prefix read would miss it."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 200, 30)).save(buf, format="JPEG")
    plain = buf.getvalue()
    # Three 60 KB comment (COM) segments straight after start-of-image.
    payload = b"c" * 60_000
    com = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
    data = plain[:2] + com * 3 + plain[2:]
    assert data.find(b"\xff\xc0") > 64 * 1024, "the fixture's SOF must be late"
    return data


@pytest.fixture
def files(tmp_path) -> dict[str, str]:
    paths = {
        "png": tmp_path / "a.png",
        "jpeg": tmp_path / "late.jpg",
    }
    paths["png"].write_bytes(make_rect_png(height=30, width=50, channels=4))
    paths["jpeg"].write_bytes(_jpeg_with_a_late_header(70, 40))
    return {k: str(v) for k, v in paths.items()}


@plugin_required
class TestMetadataFromPaths:
    def test_paths_agree_with_bytes(self, files) -> None:
        lf = pl.LazyFrame({"p": [files["png"], None, files["jpeg"]]})
        raw = pl.col("p").cv.read_bytes(allowed_roots=["*"])
        for method in ("width", "height", "channels", "image_dtype"):
            by_path = (
                lf.select(getattr(pl.col("p").cv, method)(allowed_roots=["*"]))
                .collect()
                .to_series()
            )
            by_bytes = lf.select(getattr(raw.cv, method)()).collect().to_series()
            assert by_path.to_list() == by_bytes.to_list(), method
        widths = lf.select(pl.col("p").cv.width(allowed_roots=["*"])).collect()
        assert widths.to_series().to_list() == [50, None, 70]

    def test_image_info_is_every_field_from_one_read(self, files) -> None:
        lf = pl.LazyFrame({"p": [files["png"], files["jpeg"]]})
        out = lf.select(pl.col("p").cv.image_info(allowed_roots=["*"])).collect()
        assert out.schema["p"] == pl.Struct(
            {
                "width": pl.Int64,
                "height": pl.Int64,
                "channels": pl.Int64,
                "dtype": pl.String,
                "orientation": pl.Int64,
            }
        )
        assert out.to_series().to_list() == [
            {
                "width": 50,
                "height": 30,
                "channels": 4,
                "dtype": "uint8",
                "orientation": None,
            },
            {
                "width": 70,
                "height": 40,
                "channels": 3,
                "dtype": "uint8",
                "orientation": None,
            },
        ]

    def test_image_info_over_bytes(self, files) -> None:
        lf = pl.LazyFrame({"p": [files["png"]]})
        out = (
            lf.select(pl.col("p").cv.read_bytes(allowed_roots=["*"]).cv.image_info())
            .collect()
            .item()
        )
        assert out == {
            "width": 50,
            "height": 30,
            "channels": 4,
            "dtype": "uint8",
            "orientation": None,
        }

    def test_an_unreadable_path_raises_or_nulls(self, tmp_path) -> None:
        lf = pl.LazyFrame({"p": [str(tmp_path / "missing.png")]})
        with pytest.raises(pl.exceptions.ComputeError, match="missing.png"):
            lf.select(pl.col("p").cv.width(allowed_roots=[str(tmp_path)])).collect()
        nulled = lf.select(
            pl.col("p").cv.width(on_error="null", allowed_roots=[str(tmp_path)])
        ).collect()
        assert nulled.item() is None

    def test_allowed_roots_sandbox_the_read(self, files, tmp_path) -> None:
        lf = pl.LazyFrame({"p": [files["png"]]})
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        with pytest.raises(pl.exceptions.ComputeError, match="allowed"):
            lf.select(pl.col("p").cv.width(allowed_roots=[str(elsewhere)])).collect()
        assert (
            lf.select(pl.col("p").cv.width(allowed_roots=[str(tmp_path)]))
            .collect()
            .item()
            == 50
        )

    def test_a_number_that_the_end_of_a_read_cuts_is_read_whole(self, tmp_path) -> None:
        """The header of a PNM is text, and that of a bitmap ends with the height.
        Cut off within it, it gave the digits before the cut: 48 for 480."""
        head = b"P4\n#" + b"c" * (65_534 - 4 - 3) + b"\n8 480\n"
        assert head[65_534:65_537] == b"480", "the first read ends within the height"
        path = tmp_path / "commented.pbm"
        path.write_bytes(head + bytes(480))
        lf = pl.LazyFrame({"p": [str(path)], "b": [path.read_bytes()]})
        assert lf.select(pl.col("b").cv.height()).collect().item() == 480
        for method in ("width", "height", "channels", "image_dtype", "image_info"):
            by_path = getattr(pl.col("p").cv, method)(allowed_roots=[str(tmp_path)])
            by_bytes = getattr(pl.col("b").cv, method)()
            out = lf.select(p=by_path, b=by_bytes).collect()
            assert out["p"].to_list() == out["b"].to_list(), method
        # And a file that ends with its header is all there is.
        lf = pl.LazyFrame({"b": [b"P4\n8 480\n"]})
        assert lf.select(pl.col("b").cv.height()).collect().item() == 480

    def test_path_options_on_a_binary_column_are_refused(self, files) -> None:
        lf = pl.LazyFrame({"p": [files["png"]]})
        raw = pl.col("p").cv.read_bytes(allowed_roots=["*"])
        with pytest.raises(pl.exceptions.ComputeError, match="apply to a path column"):
            lf.select(raw.cv.width(on_error="null")).collect()

    def test_many_paths_keep_row_order_and_the_first_error(self, tmp_path) -> None:
        # Enough rows for the call to split them over the pool: each row's
        # value must still be its own file's, and an error the earliest row's.
        # One call, so an eager one: streaming makes a call of every morsel.
        paths = []
        for i in range(400):
            p = tmp_path / f"{i}.png"
            Image.new("L", (i + 1, 2)).save(p)
            paths.append(str(p))
        width = pl.col("p").cv.width(allowed_roots=["*"])
        with eager_call("the in-memory engine gives the plugin every row at once"):
            widths = pl.DataFrame({"p": paths}).select(width).to_series()
        assert widths.to_list() == list(range(1, 401))
        broken = paths.copy()
        broken[150] = str(tmp_path / "missing-150.png")
        broken[350] = str(tmp_path / "missing-350.png")
        with pytest.raises(pl.exceptions.ComputeError, match="missing-150"):
            with eager_call("the in-memory engine gives the plugin every row at once"):
                pl.DataFrame({"p": broken}).select(width)
