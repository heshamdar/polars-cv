"""The reductions, against NumPy: one ``Reduction`` authority for every reducer.

``label_reduce`` (a contour region's pixels), ``reduce(mask=)`` (the pixels
a mask selects) and ``statistics()`` all reduce with the same definitions:
``sum``, ``mean``, ``min``, ``max``, ``std`` (population), ``sample_std``, ``median``,
``percentile`` (NumPy's linear interpolation, with ``q``) and ``count``. Over
no pixels each is NaN, except ``sum`` and ``count`` (0).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv.geometry.schemas import CONTOUR_SET_SCHEMA
from polars_cv.lazy import LazyPipelineExpr
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

H, W = 8, 10
IMG = np.random.default_rng(7).integers(0, 100, (H, W)).astype(np.float64)

#: Reduction name → NumPy over the selected values.
NUMPY = {
    "sum": np.sum,
    "mean": np.mean,
    "min": np.min,
    "max": np.max,
    "std": np.std,
    "sample_std": lambda v, axis=None: np.std(v, axis=axis, ddof=1),
    "median": np.median,
    "count": lambda v: float(v.size),
}


def test_numpy_covers_every_statistic() -> None:
    """Every sweep below parametrizes over ``NUMPY``: a statistic added to
    the engine's ``Statistic`` and not here would go untested everywhere."""
    from polars_cv._types import Statistic

    assert set(NUMPY) == {s.value for s in Statistic}


def _square(x0: float, y0: float, x1: float, y1: float) -> dict:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return {
        "exterior": [{"x": x, "y": y} for x, y in pts],
        "holes": [],
        "is_closed": True,
    }


#: Two regions, as bboxes: their pixels are plain slices of the image.
REGIONS = [_square(2, 1, 6, 5), _square(0, 4, 3, 8)]
SLICES = [IMG[1:5, 2:6], IMG[4:8, 0:3]]


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"a": pl.Series("a", IMG[np.newaxis]), "c": [REGIONS]},
        schema_overrides={"c": CONTOUR_SET_SCHEMA},
    )


class TestLabelReduce:
    @pytest.mark.parametrize("reduction", sorted(NUMPY))
    def test_every_reduction_matches_numpy(self, reduction: str) -> None:
        pipe = (
            Pipeline()
            .source("array")
            .label_reduce(pl.col("c"), reduction=reduction, region_mode="bbox")
        )
        got = _frame().lazy().select(pl.col("a").cv.pipe(pipe).sink()).collect().item()
        np.testing.assert_allclose(got, [NUMPY[reduction](s) for s in SLICES])

    @pytest.mark.parametrize("reduction", sorted(NUMPY))
    def test_a_region_with_no_pixels_is_nan_or_zero(self, reduction: str) -> None:
        """Over no pixels, as every reduction: NaN, but 0 for a sum or a
        count. A region outside the image, and one with no points."""
        empty = {"exterior": [], "holes": [], "is_closed": True}
        frame = pl.LazyFrame(
            {
                "a": pl.Series("a", IMG[np.newaxis]),
                "c": [[_square(90, 90, 94, 94), empty]],
            },
            schema_overrides={"c": CONTOUR_SET_SCHEMA},
        )
        pipe = Pipeline().source("array").label_reduce(pl.col("c"), reduction=reduction)
        got = frame.select(pl.col("a").cv.pipe(pipe).sink()).collect().item()
        want = 0.0 if reduction in ("sum", "count") else np.nan
        np.testing.assert_array_equal(got, [want, want])
        # +0, as NumPy's sum of nothing (it was -0, Rust's `Sum` identity).
        assert not np.signbit(np.asarray(got, np.float64)).any(), got

    @pytest.mark.parametrize("q", [0.0, 10.0, 62.5, 100.0])
    def test_percentile_matches_numpy(self, q: float) -> None:
        pipe = (
            Pipeline()
            .source("array")
            .label_reduce(pl.col("c"), reduction=f"p{q:g}", region_mode="bbox")
        )
        got = _frame().lazy().select(pl.col("a").cv.pipe(pipe).sink()).collect().item()
        np.testing.assert_allclose(got, [np.percentile(s, q) for s in SLICES])

    def test_the_contour_accessor_takes_the_same_reductions(self) -> None:
        got = (
            _frame()
            .lazy()
            .select(
                pl.col("c").contour.label_reduce(
                    pl.col("a"), reduction="p90", region_mode="bbox"
                )
            )
            .collect()
            .item()
        )
        np.testing.assert_allclose(got, [np.percentile(s, 90.0) for s in SLICES])

    @pytest.mark.parametrize(
        ("reduction", "match"),
        [
            ("percentile", r"unknown reduction 'percentile'.*p90"),
            ("p150", r"p150.*outside \[0, 100\]"),
            ("pmax", "unknown reduction 'pmax'"),
            # The digits of a percentile only: no sign, space or exponent
            # that is not negative.
            ("p+50", "unknown reduction 'p\\+50'"),
            ("p5e1", "unknown reduction 'p5e1'"),
            ("p 50", "unknown reduction 'p 50'"),
            ("p50.", "unknown reduction 'p50.'"),
            ("pinf", "unknown reduction 'pinf'"),
        ],
    )
    def test_a_percentile_is_spelled_pNN(self, reduction: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            Pipeline().source("array").label_reduce(pl.col("c"), reduction=reduction)


def _reduced(arr: np.ndarray, pipe: Pipeline) -> np.ndarray:
    dtype = {np.uint8: pl.UInt8, np.int16: pl.Int16, np.float32: pl.Float32}[
        arr.dtype.type
    ]
    frame = pl.LazyFrame(
        {"a": pl.Series("a", arr[np.newaxis], dtype=pl.Array(dtype, arr.shape))}
    )
    sink = None if pipe.current_domain() == "scalar" else "list"
    out = frame.select(pl.col("a").cv.pipe(pipe).sink(sink)).collect().item()
    return np.asarray(out.to_list() if isinstance(out, pl.Series) else out, np.float64)


class TestReduce:
    """``reduce(reduction, axis=)``: any reduction, globally or along an
    axis."""

    @pytest.mark.parametrize("axis", [None, 0, 1])
    @pytest.mark.parametrize("reduction", [*sorted(NUMPY), "p90"])
    def test_matches_numpy(self, reduction: str, axis: int | None) -> None:
        pipe = Pipeline().source("array").reduce(reduction, axis=axis)
        got = _reduced(IMG.astype(np.float32), pipe)
        x = IMG.astype(np.float32).astype(np.float64)
        if reduction == "count":
            want = x.size if axis is None else np.full(x.shape[1 - axis], x.shape[axis])
        elif reduction == "p90":
            want = np.percentile(x, 90, axis=axis)
        else:
            want = NUMPY[reduction](x, axis=axis)
        np.testing.assert_allclose(got, want, rtol=1e-12)

    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32])
    @pytest.mark.parametrize("reduction", ["min", "max"])
    @pytest.mark.parametrize("axis", [None, 0, 1])
    def test_a_min_or_max_casts_back_exactly(self, reduction, dtype, axis) -> None:
        """``reduce("min"/"max")`` is f64; ``.cast()`` gives the input's dtype
        back bit for bit, as the dedicated ops it replaced kept it."""
        arr = (IMG - 40).astype(dtype)
        got = _reduced(arr, Pipeline().source("array").reduce(reduction, axis=axis))
        want = getattr(np, reduction)(arr, axis=axis)
        np.testing.assert_array_equal(got, want)
        assert np.array_equal(got.astype(dtype), want)


class TestAxes:
    def test_reduce_percentile_refuses_q_outside_0_100(self) -> None:
        """As every percentile here does; it used to clamp to the max."""
        with pytest.raises(ValueError, match=r"outside \[0, 100\]"):
            Pipeline().source("array").reduce("p150")
        pipe = Pipeline().source("array").reduce(pl.format("p{}", pl.col("q")))
        frame = _frame().with_columns(q=pl.lit(150.0))
        with pytest.raises(pl.exceptions.ComputeError, match=r"outside \[0, 100\]"):
            frame.lazy().select(pl.col("a").cv.pipe(pipe).sink()).collect()


RNG = np.random.default_rng(11)
MASK = np.where(RNG.random((H, W)) < 0.5, 255, 0).astype(np.uint8)
MASK[:, 3] = 0  # a column with no masked pixel
RGB = RNG.integers(0, 100, (H, W, 3)).astype(np.float64)


def _masked_frame(mask: np.ndarray = MASK, img: np.ndarray = IMG) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": pl.Series("a", img[np.newaxis]),
            "m": pl.Series("m", mask[np.newaxis]),
        }
    )


def _masked(reduction: str, axis: int | None = None, **frame):
    img = pl.col("a").cv.pipe(Pipeline().source("array"))
    mask = pl.col("m").cv.pipe(Pipeline().source("array"))
    expr = img.reduce(reduction, axis=axis, mask=mask)
    out = (
        _masked_frame(**frame)
        .lazy()
        .select(expr.sink(None if axis is None else "tensor"))
        .collect()
    )
    if axis is None:
        return out.item()
    from polars_cv import numpy_from_struct

    return numpy_from_struct(out.item())


def _numpy_masked(values: np.ndarray, keep: np.ndarray, reduction: str) -> float:
    selected = values[keep]
    if reduction == "count":
        return float(selected.size)
    if reduction == "sum":
        return float(selected.sum())
    if selected.size == 0:
        return float("nan")
    if reduction.startswith("p") and reduction[1:].replace(".", "").isdigit():
        return float(np.percentile(selected, float(reduction[1:])))
    return float(NUMPY[reduction](selected))


class TestMasked:
    @pytest.mark.parametrize("reduction", sorted(NUMPY))
    def test_global_matches_numpy(self, reduction: str) -> None:
        got = _masked(reduction)
        np.testing.assert_allclose(got, _numpy_masked(IMG, MASK > 0, reduction))

    @pytest.mark.parametrize("reduction", [*sorted(NUMPY), "p75"])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_along_an_axis_matches_numpy(self, reduction: str, axis: int) -> None:
        got = _masked(reduction, axis=axis)
        keep = MASK > 0
        lines = range(W) if axis == 0 else range(H)
        want = [
            _numpy_masked(
                IMG[:, i] if axis == 0 else IMG[i],
                keep[:, i] if axis == 0 else keep[i],
                reduction,
            )
            for i in lines
        ]
        np.testing.assert_allclose(got, want)

    def test_a_per_row_reduction_may_mix_percentiles_and_statistics(self) -> None:
        """The percentile is part of the reduction's value, so a column of
        them is one parameter; a separate ``q`` could only fit one kind."""
        two = pl.concat([_masked_frame(), _masked_frame()])
        frame = tall(two.with_columns(r=pl.Series(["p90", "mean"])))
        img = pl.col("a").cv.pipe(Pipeline().source("array"))
        mask = pl.col("m").cv.pipe(Pipeline().source("array"))
        got = (
            frame.lazy()
            .select(img.reduce(pl.col("r"), mask=mask).sink())
            .collect()
            .to_series()
        )
        np.testing.assert_allclose(
            got.head(2).to_list(),
            [_numpy_masked(IMG, MASK > 0, "p90"), _numpy_masked(IMG, MASK > 0, "mean")],
        )

    def test_a_line_with_no_masked_pixel_is_nan_and_counts_zero(self) -> None:
        assert np.isnan(_masked("median", axis=0)[3])
        assert _masked("count", axis=0)[3] == 0
        assert _masked("sum", axis=0)[3] == 0

    def test_a_float_mask_selects_its_positive_pixels(self) -> None:
        soft = np.where(MASK > 0, 0.25, 0.0)
        got = _masked("mean", mask=soft)
        np.testing.assert_allclose(got, IMG[MASK > 0].mean())

    def test_channels_are_reduced_together_or_kept_along_an_axis(self) -> None:
        keep = MASK > 0
        np.testing.assert_allclose(_masked("max", img=RGB), RGB[keep].max())
        got = _masked("mean", axis=1, img=RGB)
        assert got.shape == (H, 3)
        np.testing.assert_allclose(
            got[0], RGB[0][keep[0]].mean(axis=0) if keep[0].any() else np.nan
        )

    def test_another_mask_dtype_is_refused(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="mask"):
            _masked("mean", mask=MASK.astype(np.int32))

    def test_a_mask_of_another_size_is_refused(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError):
            _masked("mean", mask=MASK[:, :4])

    def test_an_axis_past_the_image_plane_is_refused(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            _masked("mean", axis=2, img=RGB)


def _selected(**frame) -> np.ndarray:
    img = pl.col("a").cv.pipe(Pipeline().source("array"))
    mask = pl.col("m").cv.pipe(Pipeline().source("array"))
    out = (
        _masked_frame(**frame)
        .lazy()
        .select(img.masked_select(mask).sink("tensor"))
        .collect()
    )
    from polars_cv import numpy_from_struct

    return numpy_from_struct(out.item())


class TestMaskedSelect:
    """``masked_select`` is the values a mask selects, as NumPy's boolean
    indexing gives them: row-major, every channel of a pixel together, in the
    image's dtype."""

    def test_is_numpys_boolean_index(self) -> None:
        got = _selected()
        want = IMG[MASK > 0].ravel()
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)

    def test_keeps_every_channel_of_a_selected_pixel(self) -> None:
        np.testing.assert_array_equal(_selected(img=RGB), RGB[MASK > 0].ravel())

    def test_a_float_or_one_channel_mask_selects_its_positive_pixels(self) -> None:
        soft = np.where(MASK > 0, 0.25, 0.0)
        np.testing.assert_array_equal(_selected(mask=soft), IMG[MASK > 0])
        np.testing.assert_array_equal(_selected(mask=MASK[..., None]), IMG[MASK > 0])

    def test_no_selected_pixel_is_an_empty_vector(self) -> None:
        got = _selected(mask=np.zeros_like(MASK))
        assert got.shape == (0,)

    def test_another_mask_dtype_is_refused_by_name(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="masked_select.*mask"):
            _selected(mask=MASK.astype(np.int32))


class TestStatistics:
    def _img(self):
        return pl.col("a").cv.pipe(Pipeline().source("array"))

    def _mask(self):
        return pl.col("m").cv.pipe(Pipeline().source("array"))

    def test_masked_statistics_match_numpy(self) -> None:
        include = ["mean", "median", "p10", "p90", "count", "std"]
        got = (
            _masked_frame()
            .lazy()
            .select(self._img().statistics(include=include, mask=self._mask()).sink())
            .collect()
            .item()
        )
        sel = IMG[MASK > 0]
        want = {
            "mean": sel.mean(),
            "median": np.median(sel),
            "p10": np.percentile(sel, 10),
            "p90": np.percentile(sel, 90),
            "count": float(sel.size),
            "std": sel.std(),
        }
        assert set(got) == set(include)
        for name, value in want.items():
            np.testing.assert_allclose(got[name], value, err_msg=name)

    def test_masked_statistics_gather_the_masked_values_once(self) -> None:
        """Every statistic reads one ``masked_select`` node rather than
        casting and scanning the image and mask again per statistic."""
        from tests._plan_view import op_names

        include = ["mean", "std", "min", "max", "p90"]
        stats = self._img().statistics(include=include, mask=self._mask())
        ops = [
            op for node in stats._collect_dependency_graph() for op in op_names(node)
        ]
        assert ops.count("masked_select") == 1, ops
        assert "reduce_masked" not in ops, ops

    def test_unmasked_median_and_percentiles(self) -> None:
        got = (
            _masked_frame()
            .lazy()
            .select(self._img().statistics(include=["median", "p25", "p62.5"]).sink())
            .collect()
            .item()
        )
        np.testing.assert_allclose(got["median"], np.median(IMG))
        np.testing.assert_allclose(got["p25"], np.percentile(IMG, 25))
        np.testing.assert_allclose(got["p62.5"], np.percentile(IMG, 62.5))

    def test_count_without_a_mask_counts_every_value(self) -> None:
        got = (
            _frame()
            .lazy()
            .select(self._img().statistics(include=["count"]).sink())
            .collect()
            .item()
        )
        assert got["count"] == IMG.size

    @pytest.mark.parametrize("name", ["p101", "p", "px", "mode"])
    def test_an_unknown_statistic_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match=f"reduction '{name}'"):
            self._img().statistics(include=[name])


class TestRegionStats:
    def test_several_maps_reduced_per_region(self) -> None:
        from polars_cv import region_stats

        heat = pl.col("a").cv.pipe(Pipeline().source("array"))
        other = pl.col("b").cv.pipe(Pipeline().source("array"))
        frame = _frame().with_columns(b=pl.Series("b", (IMG * 2)[np.newaxis]))
        out = (
            frame.lazy()
            .select(
                stats=region_stats(
                    pl.col("c"),
                    {
                        "heat_max": (heat, "max"),
                        "heat_p90": (heat, "p90"),
                        "other_min": (other, "min"),
                        "area": (heat, "count"),
                    },
                    region_mode="bbox",
                ).sink()
            )
            .collect()
        )
        got = out.item()
        assert set(got) == {"heat_max", "heat_p90", "other_min", "area"}
        np.testing.assert_allclose(got["heat_max"], [s.max() for s in SLICES])
        np.testing.assert_allclose(
            got["heat_p90"], [np.percentile(s, 90) for s in SLICES]
        )
        np.testing.assert_allclose(got["other_min"], [2 * s.min() for s in SLICES])
        np.testing.assert_allclose(got["area"], [s.size for s in SLICES])
        # One row per region, as the struct of equal-length lists explodes.
        rows = out.unnest("stats").explode(pl.all())
        assert rows.height == len(REGIONS)

    def test_regions_shared_in_a_row_are_only_those_of_one_mode_and_plane(
        self,
    ) -> None:
        """The steps of one row share a contour set's regions (one scan for
        every map), but only at one region mode and plane size: each output
        here is what its own graph gives."""
        sizes = {"a": IMG, "b": np.pad(IMG, ((0, 3), (0, 5)))}
        # A triangle (its bbox holds more pixels than it) and a square whose
        # edges run through pixel centres (its boundary holds more), so the
        # three modes find three different regions.
        triangle = {
            "exterior": [{"x": x, "y": y} for x, y in [(0, 0), (7, 0), (0, 7)]],
            "holes": [],
            "is_closed": True,
        }
        frame = pl.DataFrame(
            {
                "a": pl.Series("a", IMG[np.newaxis]),
                "c": [[triangle, _square(1.5, 1.5, 5.5, 5.5)]],
            },
            schema_overrides={"c": CONTOUR_SET_SCHEMA},
        ).with_columns(b=pl.Series("b", sizes["b"][np.newaxis]))

        def reduced(col: str, mode: str) -> LazyPipelineExpr:
            img = pl.col(col).cv.pipe(Pipeline().source("array"))
            step = Pipeline().label_reduce(
                pl.col("c"), reduction="sum", region_mode=mode
            )
            return img.pipe(step).alias(f"{col}_{mode}")

        cases = [(c, m) for c in sizes for m in ("interior", "boundary", "bbox")]
        nodes = [reduced(c, m) for c, m in cases]
        together = (
            frame.lazy()
            .select(
                s=nodes[0]
                .merge_pipe(*nodes[1:])
                .sink({f"{c}_{m}": None for c, m in cases})
            )
            .collect()
            .item()
        )
        for c, m in cases:
            alone = frame.lazy().select(reduced(c, m).sink()).collect().item()
            np.testing.assert_array_equal(
                together[f"{c}_{m}"], alone, err_msg=f"{c}_{m}"
            )
        modes = [together[f"a_{m}"] for m in ("interior", "boundary", "bbox")]
        assert len({tuple(v) for v in modes}) == 3, modes


class TestNormalizeWindows:
    """``normalize_percentile`` / ``normalize_range``: a window mapped to
    [0, 1], clipped outside it. Each its own op, so ``low`` and ``high`` are
    required fields rather than ``normalize`` fields read by two methods."""

    def _run(self, pipe: Pipeline, **columns) -> np.ndarray:
        from polars_cv import numpy_from_struct

        frame = _frame().with_columns(**{k: pl.lit(v) for k, v in columns.items()})
        return numpy_from_struct(
            frame.lazy()
            .select(pl.col("a").cv.pipe(pipe).sink("tensor"))
            .collect()
            .item()
        )

    @pytest.mark.parametrize(("low", "high"), [(2.0, 98.0), (0.0, 100.0), (25.0, 30.0)])
    def test_percentile_window(self, low: float, high: float) -> None:
        got = self._run(
            Pipeline().source("array").normalize_percentile(low=low, high=high)
        )
        lo, hi = np.percentile(IMG, [low, high])
        np.testing.assert_allclose(
            got, np.clip((IMG - lo) / (hi - lo), 0, 1), atol=1e-6
        )
        assert got.dtype == np.float32

    def test_a_nan_pixel_makes_the_percentile_window_nan(self) -> None:
        """As ``np.percentile`` and ``minmax``: an unknown window is NaN, not
        the empty window's zeros."""
        from polars_cv import numpy_from_struct

        img = np.arange(16, dtype=np.float32).reshape(4, 4)
        img[1, 2] = np.nan
        frame = pl.LazyFrame({"a": pl.Series("a", img[np.newaxis])})
        for pipe in (
            Pipeline().source("array").normalize_percentile(low=2.0, high=98.0),
            Pipeline().source("array").normalize(method="minmax"),
        ):
            out = (
                frame.select(pl.col("a").cv.pipe(pipe).sink("tensor")).collect().item()
            )
            assert np.isnan(numpy_from_struct(out)).all(), pipe

    def test_range_window_per_row(self) -> None:
        pipe = (
            Pipeline()
            .source("array")
            .normalize_range(low=pl.col("lo"), high=pl.col("hi"))
        )
        got = self._run(pipe, lo=20.0, hi=60.0)
        np.testing.assert_allclose(got, np.clip((IMG - 20) / 40, 0, 1), atol=1e-6)

    @pytest.mark.parametrize(
        ("op", "low", "high", "match"),
        [
            ("normalize_percentile", -1.0, 50.0, r"\[0, 100\]"),
            ("normalize_percentile", 50.0, 150.0, r"\[0, 100\]"),
            ("normalize_percentile", 60.0, 40.0, "below"),
            ("normalize_range", 5.0, 5.0, "below"),
        ],
    )
    def test_refusals(self, op: str, low: float, high: float, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            getattr(Pipeline().source("array"), op)(low=low, high=high)


class TestNormalizePercentileMasked:
    """``normalize_percentile(mask=)``: ``normalize_percentile``'s window
    taken from the pixels a mask selects (a lesion's 1st-99th percentile),
    applied to the whole image."""

    def _run(self, low, high, mask=MASK, img=IMG, **kw) -> np.ndarray:
        from polars_cv import numpy_from_struct

        frame = _masked_frame(mask=mask, img=img).with_columns(lo=2.0, hi=90.0)
        image = pl.col("a").cv.pipe(Pipeline().source("array"))
        selector = pl.col("m").cv.pipe(Pipeline().source("array"))
        expr = image.normalize_percentile(low=low, high=high, mask=selector, **kw)
        return numpy_from_struct(
            frame.lazy().select(expr.sink("tensor")).collect().item()
        )

    @pytest.mark.parametrize(("low", "high"), [(2.0, 98.0), (0.0, 100.0), (25.0, 30.0)])
    def test_the_window_is_the_masked_pixels_percentiles(
        self, low: float, high: float
    ) -> None:
        lo, hi = np.percentile(IMG[MASK > 0], [low, high])
        got = self._run(low, high)
        np.testing.assert_allclose(
            got, np.clip((IMG - lo) / (hi - lo), 0, 1), atol=1e-6
        )
        assert got.dtype == np.float32

    def test_a_mask_of_every_pixel_is_normalize_percentile(self) -> None:
        from polars_cv import numpy_from_struct

        every = np.full_like(MASK, 255)
        frame = _masked_frame(mask=every)
        whole = Pipeline().source("array").normalize_percentile(low=5.0, high=95.0)
        want = numpy_from_struct(
            frame.lazy()
            .select(pl.col("a").cv.pipe(whole).sink("tensor"))
            .collect()
            .item()
        )
        np.testing.assert_array_equal(self._run(5.0, 95.0, mask=every), want)

    def test_per_row_percentiles(self) -> None:
        lo, hi = np.percentile(IMG[MASK > 0], [2.0, 90.0])
        got = self._run(pl.col("lo"), pl.col("hi"))
        np.testing.assert_allclose(
            got, np.clip((IMG - lo) / (hi - lo), 0, 1), atol=1e-6
        )

    def test_out_dtype(self) -> None:
        assert self._run(2.0, 98.0, out_dtype="f64").dtype == np.float64

    def test_a_constant_region_is_the_empty_windows_zeros(self) -> None:
        img = IMG.copy()
        img[MASK > 0] = 42.0
        assert not self._run(2.0, 98.0, img=img).any()

    def test_no_masked_pixel_is_an_unknown_nan_window(self) -> None:
        assert np.isnan(self._run(2.0, 98.0, mask=np.zeros_like(MASK))).all()

    @pytest.mark.parametrize(
        ("low", "high", "match"),
        [(-1.0, 50.0, r"\[0, 100\]"), (60.0, 40.0, "below")],
    )
    def test_refusals(self, low: float, high: float, match: str) -> None:
        image = pl.col("a").cv.pipe(Pipeline().source("array"))
        selector = pl.col("m").cv.pipe(Pipeline().source("array"))
        with pytest.raises(ValueError, match=match):
            image.normalize_percentile(low=low, high=high, mask=selector)

    def test_another_mask_dtype_is_refused(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="mask"):
            self._run(2.0, 98.0, mask=MASK.astype(np.int32))


class TestOnePercentileRule:
    """Every percentile is the one ``Percent``: ``reduce("pNN")``,
    ``rank_filter(q)`` and ``normalize_percentile``'s
    edges take the same values and refuse the same ones, in the same words."""

    BUILD = {
        "reduce": lambda p, q: p.reduce(f"p{q}"),
        "rank_filter": lambda p, q: p.rank_filter(height=3, width=3, q=q),
        "normalize_percentile": lambda p, q: p.normalize_percentile(low=0.0, high=q),
    }

    @pytest.mark.parametrize("op", sorted(BUILD))
    @pytest.mark.parametrize("q", [100.5, 250])
    def test_outside_0_100_is_refused_alike(self, op: str, q: float) -> None:
        with pytest.raises(ValueError, match=rf"{q} is outside \[0, 100\]"):
            self.BUILD[op](Pipeline().source("array"), q)

    @pytest.mark.parametrize("op", sorted(BUILD))
    def test_any_decimals_are_taken_alike(self, op: str) -> None:
        self.BUILD[op](Pipeline().source("array"), 33.333)

    def test_a_percentile_with_decimals_matches_numpy(self) -> None:
        got = _reduced(
            IMG.astype(np.float32), Pipeline().source("array").reduce("p33.333")
        )
        np.testing.assert_allclose(got, np.percentile(IMG, 33.333), rtol=1e-12)

    @pytest.mark.parametrize("q", [1e-05, 9e-06, 1.234e-07, 1e-300])
    def test_a_percentile_near_0_is_taken_as_a_float_is_written(self, q) -> None:
        """Python and Polars write a small float with an exponent, so an
        f-string and ``pl.format`` do."""
        want = np.percentile(IMG, q)
        x = IMG.astype(np.float32)
        literal = _reduced(x, Pipeline().source("array").reduce(f"p{q}"))
        np.testing.assert_allclose(literal, want, rtol=1e-12)
        pipe = Pipeline().source("array").reduce(pl.format("p{}", pl.col("q")))
        frame = _frame().with_columns(q=pl.lit(q))
        got = frame.lazy().select(pl.col("a").cv.pipe(pipe).sink()).collect().item()
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_a_per_row_q_outside_0_100_names_its_op_and_field(self) -> None:
        frame = _frame().with_columns(q=pl.lit(150.0))
        pipe = Pipeline().source("array").reduce(pl.format("p{}", pl.col("q")))
        with pytest.raises(
            pl.exceptions.ComputeError,
            match=r"reduce: reduction: .*'p150.0': q = 150 is outside \[0, 100\]",
        ):
            frame.lazy().select(pl.col("a").cv.pipe(pipe).sink()).collect()


class TestNormalizePreset:
    """``normalize_preset(mean, std)``: ``(x - mean[c]) / std[c]`` per channel.
    Its own op, so ``mean`` and ``std`` are required rather than ``normalize``
    fields read by one method."""

    RGB = np.random.default_rng(3).random((4, 5, 3)).astype(np.float32)

    def _run(self, pipe: Pipeline) -> np.ndarray:
        from polars_cv import numpy_from_struct

        frame = pl.LazyFrame({"a": pl.Series("a", self.RGB[np.newaxis])})
        out = frame.select(pl.col("a").cv.pipe(pipe).sink("tensor")).collect().item()
        return numpy_from_struct(out)

    def test_matches_numpy(self) -> None:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        got = self._run(Pipeline().source("array").normalize_preset(mean=mean, std=std))
        want = (self.RGB - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
        np.testing.assert_allclose(got, want, rtol=1e-6)

    @pytest.mark.parametrize(
        ("mean", "std", "match"),
        [
            (
                [0.5, 0.5],
                [0.5, 0.5, 0.5],
                r"mean length \(2\) must match std length \(3\)",
            ),
            ([0.5], [0.5], "channel count"),
        ],
    )
    def test_refusals(self, mean, std, match) -> None:
        with pytest.raises(ValueError, match=match):
            Pipeline().source("array", dtype="f32").assert_shape(
                dims=[4, 5, 3]
            ).normalize_preset(mean=mean, std=std)
