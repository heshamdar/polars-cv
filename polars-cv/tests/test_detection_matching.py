"""
Integration tests for detection-matching contour primitives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv.geometry import CONTOUR_SET_SCHEMA
from tests.conftest import plugin_required

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture  # noqa: F401
    from _pytest.fixtures import FixtureRequest  # noqa: F401
    from _pytest.logging import LogCaptureFixture  # noqa: F401
    from _pytest.monkeypatch import MonkeyPatch  # noqa: F401
    from pytest_mock.plugin import MockerFixture  # noqa: F401


def _square(x: float, y: float, size: float) -> dict[str, object]:
    """
    Create a square contour dictionary.

    Args:
        x: Top-left x coordinate.
        y: Top-left y coordinate.
        size: Side length.

    Returns:
        A contour dictionary matching CONTOUR_SCHEMA.
    """
    return {
        "exterior": [
            {"x": x, "y": y},
            {"x": x + size, "y": y},
            {"x": x + size, "y": y + size},
            {"x": x, "y": y + size},
        ],
        "holes": [],
        "is_closed": True,
    }


@plugin_required
class TestPairwiseIoUPrimitive:
    """Tests for `contour.pairwise_iou`."""

    def test_pairwise_iou_matrix_shape(self) -> None:
        """It returns an N x M matrix aligned to contour-set inputs."""
        lf = pl.LazyFrame(
            {
                "preds": [[_square(0.0, 0.0, 10.0), _square(20.0, 20.0, 10.0)]],
                "gts": [[_square(0.0, 0.0, 10.0), _square(50.0, 50.0, 10.0)]],
            },
            schema={"preds": CONTOUR_SET_SCHEMA, "gts": CONTOUR_SET_SCHEMA},
        )
        out = lf.with_columns(
            iou_matrix=pl.col("preds").contour.pairwise_iou(pl.col("gts"))
        ).collect()
        matrix = out["iou_matrix"][0]
        assert len(matrix) == 2
        assert len(matrix[0]) == 2
        assert matrix[0][0] == pytest.approx(1.0)
        assert matrix[0][1] == pytest.approx(0.0)

    def test_pairwise_iou_empty_predictions(self) -> None:
        """Empty predictions yield an empty outer list."""
        lf = pl.LazyFrame(
            {"preds": [[]], "gts": [[_square(0.0, 0.0, 10.0)]]},
            schema={"preds": CONTOUR_SET_SCHEMA, "gts": CONTOUR_SET_SCHEMA},
        )
        out = lf.with_columns(
            iou_matrix=pl.col("preds").contour.pairwise_iou(pl.col("gts"))
        ).collect()
        assert len(out["iou_matrix"][0]) == 0


@plugin_required
class TestLabelReducePrimitive:
    """Tests for `contour.label_reduce`."""

    def test_label_reduce_bbox_reductions(self) -> None:
        """BBox mode supports max/mean/sum reductions."""
        contour = _square(0.0, 0.0, 2.0)
        lf = pl.LazyFrame(
            {
                "preds": [[contour]],
                "heatmap": [[[1.0, 2.0], [3.0, 4.0]]],
            },
            schema={
                "preds": CONTOUR_SET_SCHEMA,
                "heatmap": pl.List(pl.List(pl.Float64)),
            },
        )
        out = lf.with_columns(
            s_max=pl.col("preds").contour.label_reduce(
                pl.col("heatmap"), reduction="max", region_mode="bbox"
            ),
            s_mean=pl.col("preds").contour.label_reduce(
                pl.col("heatmap"), reduction="mean", region_mode="bbox"
            ),
            s_sum=pl.col("preds").contour.label_reduce(
                pl.col("heatmap"), reduction="sum", region_mode="bbox"
            ),
        ).collect()
        assert out["s_max"][0][0] == pytest.approx(4.0)
        assert out["s_mean"][0][0] == pytest.approx(2.5)
        assert out["s_sum"][0][0] == pytest.approx(10.0)

    @pytest.mark.parametrize("region_mode", ["interior", "boundary", "bbox"])
    @pytest.mark.parametrize("reduction", ["max", "mean", "sum"])
    def test_buffer_space_label_reduce_matches_contour_namespace(
        self, reduction: str, region_mode: str
    ) -> None:
        """Both label_reduce entry points run the same engine routine.

        Asserted across every reduction and region mode, not just ``bbox``.
        The two used to be separate implementations, and ``bbox`` was the one
        mode they agreed on: the plugin-side copy had no ``boundary`` mode at
        all and returned 0.0 where the engine falls back to the centroid, so a
        bbox-only parity check could not see the difference.
        """
        contours = [
            _square(0.0, 0.0, 2.0),
            # Concave, and offset so the interior and bbox regions differ.
            {
                "exterior": [
                    {"x": 0.0, "y": 0.0},
                    {"x": 3.0, "y": 0.0},
                    {"x": 3.0, "y": 1.0},
                    {"x": 1.0, "y": 1.0},
                    {"x": 1.0, "y": 3.0},
                    {"x": 0.0, "y": 3.0},
                ],
                "holes": [],
                "is_closed": True,
            },
        ]
        lf = pl.LazyFrame(
            {
                "preds": [contours],
                "image": [[[1.0, 2.0, 3.0, 4.0]] * 4],
            },
            schema={
                "preds": CONTOUR_SET_SCHEMA,
                "image": pl.List(pl.List(pl.Float64)),
            },
        )
        score_pipe = (
            Pipeline()
            .source("list", dtype="f64")
            .label_reduce(
                contours=pl.col("preds"), reduction=reduction, region_mode=region_mode
            )
        )
        out = lf.with_columns(
            contour_scores=pl.col("preds").contour.label_reduce(
                image=pl.col("image"), reduction=reduction, region_mode=region_mode
            ),
            buffer_scores=pl.col("image").cv.pipe(score_pipe).sink(),
        ).collect()
        assert out["contour_scores"][0].to_list() == pytest.approx(
            out["buffer_scores"][0].to_list()
        )

    def test_subpixel_contour_falls_back_to_its_centroid(self) -> None:
        """A contour catching no pixel centre scores at its centroid, not 0.0.

        The engine has always done this; the plugin-side copy the `.contour`
        accessor used returned 0.0, which reached `metrics` as a detection that
        looked unevidenced.
        """
        tiny = {
            "exterior": [
                {"x": 2.3, "y": 2.3},
                {"x": 2.5, "y": 2.3},
                {"x": 2.5, "y": 2.5},
                {"x": 2.3, "y": 2.5},
            ],
            "holes": [],
            "is_closed": True,
        }
        image = [[0.0] * 4 for _ in range(4)]
        image[2][2] = 9.0
        lf = pl.LazyFrame(
            {"preds": [[tiny]], "image": [image]},
            schema={
                "preds": CONTOUR_SET_SCHEMA,
                "image": pl.List(pl.List(pl.Float64)),
            },
        )
        out = lf.with_columns(
            score=pl.col("preds").contour.label_reduce(
                image=pl.col("image"), reduction="max", region_mode="interior"
            )
        ).collect()
        assert out["score"][0][0] == pytest.approx(9.0)

    def test_label_reduce_rejects_an_unknown_region_mode(self) -> None:
        """Enum names come from the engine's NAMED table, shared with the graph path."""
        lf = pl.LazyFrame(
            {"preds": [[_square(0.0, 0.0, 2.0)]], "image": [[[1.0, 2.0], [3.0, 4.0]]]},
            schema={
                "preds": CONTOUR_SET_SCHEMA,
                "image": pl.List(pl.List(pl.Float64)),
            },
        )
        with pytest.raises(Exception, match="interior"):
            lf.with_columns(
                score=pl.col("preds").contour.label_reduce(
                    image=pl.col("image"), region_mode="nonsense"
                )
            ).collect()

    def test_label_reduce_accepts_array_input(self) -> None:
        """Contour label_reduce accepts fixed-size array image input."""
        contour = _square(0.0, 0.0, 2.0)
        df = pl.DataFrame(
            {
                "preds": [[contour]],
                "image": [[[1.0, 2.0], [3.0, 4.0]]],
            },
            schema={
                "preds": CONTOUR_SET_SCHEMA,
                "image": pl.List(pl.List(pl.Float64)),
            },
        ).cast({"image": pl.Array(pl.Array(pl.Float64, 2), 2)})
        out = (
            df.lazy()
            .with_columns(
                score=pl.col("preds").contour.label_reduce(
                    image=pl.col("image"), reduction="max", region_mode="bbox"
                )
            )
            .collect()
        )
        assert out["score"][0][0] == pytest.approx(4.0)


@plugin_required
class TestPolarsNativeComposition:
    """Tests pure-Polars composition for curve points."""

    def test_polars_only_threshold_sweep(self) -> None:
        """Detection outputs can be composed into threshold metrics with Polars only."""
        lf = pl.LazyFrame(
            {
                "image_id": [1, 2],
                "preds": [
                    [_square(0.0, 0.0, 10.0), _square(50.0, 50.0, 10.0)],
                    [_square(0.0, 0.0, 10.0)],
                ],
                "gts": [[_square(0.0, 0.0, 10.0)], [_square(30.0, 30.0, 10.0)]],
                "scores": [[0.95, 0.25], [0.85]],
            },
            schema={
                "image_id": pl.Int64,
                "preds": CONTOUR_SET_SCHEMA,
                "gts": CONTOUR_SET_SCHEMA,
                "scores": pl.List(pl.Float64),
            },
        )

        matched = lf.with_columns(
            match=pl.col("preds").contour.correspond(
                pl.col("gts"),
                threshold=0.5,
                # Highest confidence first: the visit order is the caller's to
                # choose, and "confidence" is a meaning only this layer knows.
                order=pl.col("scores").list.eval(
                    pl.element().rank(method="ordinal", descending=True).arg_sort()
                ),
            )
        ).collect()

        per_det = matched.select(
            "image_id",
            gt_idx=pl.col("match").struct.field("right_idx"),
            scores=pl.col("scores"),
        ).explode("gt_idx", "scores", empty_as_null=True)

        thresholds = pl.DataFrame({"threshold": [0.2, 0.8]})
        curve = (
            per_det.join(thresholds, how="cross")
            .with_columns(
                keep=pl.col("scores") >= pl.col("threshold"),
                is_tp=pl.col("gt_idx").is_not_null(),
            )
            .filter(pl.col("keep"))
            .group_by("threshold")
            .agg(
                tp=pl.col("is_tp").sum().cast(pl.Int64),
                fp=(~pl.col("is_tp")).sum().cast(pl.Int64),
            )
            .sort("threshold")
        )

        assert curve.height == 2
        assert set(curve.columns) == {"threshold", "tp", "fp"}
