"""Regenerate the TIFFs that the ``tiff`` crate (0.11.3) by itself gets wrong.

All have more bands than colours, as GDAL and tifffile write them. Neither is a
dependency here. From ``polars-cv/``::

    uv run --with rasterio --with tifffile --with imagecodecs \
        python tests/fixtures/tiff/generate.py

``tests/test_tiff_integration.py`` has the pixels, by the formula below.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import tifffile
from rasterio.windows import Window

HERE = Path(__file__).parent


def pixels(height: int, width: int, bands: int, dtype: str) -> np.ndarray:
    """Slow slopes, another one in each band, that a JPEG keeps to a level or two."""
    y, x, band = np.ogrid[:height, :width, :bands]
    return (10 + 20 * band + 2 * y + (band + 1) * x).astype(dtype)


def gdal(
    name: str, image: np.ndarray, only: Window | None = None, **options: str | int
) -> None:
    height, width, bands = image.shape
    profile = {"width": width, "height": height, "count": bands, "dtype": image.dtype}
    options |= {"photometric": "RGB", "interleave": "PIXEL"}
    with rasterio.open(HERE / name, "w", driver="GTiff", **profile, **options) as file:
        part = image[only.toslices()] if only else image
        file.write(part.transpose(2, 0, 1), window=only)


def main() -> None:
    tiles = {"tiled": "YES", "blockxsize": 16, "blockysize": 16}
    large = {"tiled": "YES", "blockxsize": 256, "blockysize": 256}
    gdal(
        "jpeg_tiles.tif",
        pixels(20, 24, 4, "u1"),
        compress="JPEG",
        jpeg_quality=95,
        **tiles,
    )
    gdal("packbits_tiles.tif", pixels(20, 24, 4, "u2"), compress="PACKBITS", **tiles)
    gdal("float_predictor.tif", pixels(20, 24, 4, "f4"), compress="LZW", predictor=3)
    gdal(
        "low_in_its_tiles.tif",
        pixels(3, 24, 4, "u1"),
        compress="DEFLATE",
        predictor=2,
        **large,
    )
    # Of its four tiles it has the first alone.
    first = Window(0, 0, 16, 16)
    gdal("sparse.tif", pixels(20, 24, 4, "u1"), first, sparse_ok="TRUE", **tiles)
    tifffile.imwrite(
        HERE / "packbits_predictor.tif",
        pixels(20, 24, 5, "u1"),
        photometric="rgb",
        planarconfig="contig",
        extrasamples=["unspecified"] * 2,
        compression="packbits",
        predictor=True,
        metadata=None,
    )


if __name__ == "__main__":
    main()
