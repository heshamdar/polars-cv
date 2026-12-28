"""End-to-end coverage of enum-valued operation parameters.

Every value of every user-facing enum must execute through the Rust plugin.
This binds together the canonical ``NAMED`` tables (view-buffer), the
executor's parameter parsers, and the actual kernels — a renamed or
mis-tabled variant fails here, not in a user's pipeline.

Invalid values are rejected by each op's typed Rust definition, which refuses
unknown strings / wrong types / out-of-range values when the pipeline is built
(``ops::tests::an_invalid_value_is_rejected_naming_its_field``).
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv._types import (
    ColorSpace,
    DType,
    FilterType,
    HashAlgorithm,
    HistogramOutput,
    NormalizeMethod,
    PadMode,
    PadPosition,
)
from tests._expr_param_runner import assert_matches_per_row_literals
from tests._plan_view import EXPR, ops_of, planned
from tests.conftest import plugin_required

#: Every test here is a structural guard: it checks the *shape* of the codebase
#: -- registries, authorities, removed surfaces, documented vocabularies --
#: rather than the numerical behaviour of a pipeline. `-m structural` is the
#: lane pre-commit runs; see `tests/AGENTS.md`. Note that the lane as a whole
#: does need the compiled extension: many structural facts are only observable
#: through the FFI, and those tests fail rather than skip without it.
pytestmark = pytest.mark.structural

if TYPE_CHECKING:
    from typing import Callable


def _patterned_png(width: int = 16, height: int = 12) -> bytes:
    """A deterministic non-uniform RGB image.

    ``create_test_png`` paints a solid colour, on which resampling filters,
    convolution kernels and channel permutations are all no-ops — a solid
    image cannot distinguish "the parameter varied per row" from "the
    parameter was silently dropped". These tests need real structure.
    """
    pytest.importorskip("PIL")
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _assert_matches_per_row_literals(
    image_bytes: bytes,
    build: "Callable[[object], Pipeline]",
    values: list,
    column: str = "p",
) -> None:
    """Assert a per-row parameter equals the literal pipeline *for each row*.

    Asserting only that two rows differ proves the parameter was not silently
    dropped, but an off-by-one in `row_idx` would produce differing rows too.
    Comparing each row against the pipeline built with that row's literal value
    pins the parameter to the correct row.

    The comparison itself lives in ``tests/_expr_param_runner.py``, which is
    the same harness the whole-table sweep in ``test_expression_op_params.py``
    runs on — the mechanism is shared rather than reimplemented here.
    """
    df = pl.DataFrame({"image": [image_bytes] * len(values), column: values})
    dynamic = assert_matches_per_row_literals(
        df,
        input_column="image",
        param_column=column,
        build=build,
        values=values,
        # These pipelines leave the source dtype at "auto", which the typed
        # `list` sink cannot plan; the numpy sink carries shape and dtype in
        # the value itself and needs no plan-time dtype.
        sink="tensor",
    )
    # Deliberately weaker than the sweep's `assert_values_vary`, which requires
    # *every* row to differ: `convolve2d(border=)` is called here with
    # "replicate" and "reflect", which coincide at a one-pixel pad, so all-
    # distinct is not a property this value set has.
    assert len({str(v) for v in dynamic}) > 1, (
        "every row produced the same output; the parameter cannot have varied"
    )


def _run(pipe: Pipeline, sink: str | None, image_bytes: bytes) -> pl.Series:
    """Execute a one-row pipeline and return the output column."""
    lf = pl.LazyFrame({"image": [image_bytes]})
    out = lf.with_columns(result=pl.col("image").cv.pipe(pipe).sink(sink)).collect()
    series = out["result"]
    assert series.null_count() == 0, f"{sink} sink produced null output"
    return series


@plugin_required
class TestEnumValuesExecutable:
    """Every Python-exposed enum value executes end-to-end."""

    @pytest.fixture()
    def image_bytes(self, create_test_png: "Callable") -> bytes:
        return create_test_png(16, 12)

    @pytest.mark.parametrize("filter_type", [f.value for f in FilterType])
    def test_resize_filters(self, image_bytes: bytes, filter_type: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=8, width=8, filter=filter_type)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("mode", [m.value for m in PadMode])
    def test_pad_modes(self, image_bytes: bytes, mode: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .pad(top=2, bottom=2, left=2, right=2, mode=mode)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("position", [p.value for p in PadPosition])
    def test_pad_positions(self, image_bytes: bytes, position: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .pad_to_size(height=32, width=32, position=position)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("algorithm", [a.value for a in HashAlgorithm])
    def test_hash_algorithms(self, image_bytes: bytes, algorithm: str) -> None:
        # perceptual_hash now produces the `vector` domain from its Rust
        # contract (GraphStep::PerceptualHash), agreeing between the eager
        # builder and the lazy continuation, so the 1-D u8 fingerprint sinks
        # directly as its own type, a list.
        pipe = Pipeline().source("image_bytes").perceptual_hash(algorithm=algorithm)
        _run(pipe, None, image_bytes)

    @pytest.mark.parametrize("output", [o.value for o in HistogramOutput])
    def test_histogram_outputs(self, image_bytes: bytes, output: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=8, output=output)
        )
        # quantized stays an image buffer, written as a tensor; every other
        # output (buckets, counts, normalized, edges) is written as its own
        # type.
        sink = "tensor" if output == "quantized" else None
        _run(pipe, sink, image_bytes)

    @pytest.mark.parametrize("closed", ["left", "right"])
    def test_histogram_closed(self, image_bytes: bytes, closed: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=8, closed=closed, output="counts")
        )
        _run(pipe, None, image_bytes)

    @pytest.mark.parametrize("method", ["minmax", "zscore"])
    def test_normalize_methods(self, image_bytes: bytes, method: str) -> None:
        assert {m.value for m in NormalizeMethod} == {"minmax", "zscore"}
        _run(
            Pipeline().source("image_bytes").normalize(method=method),
            "tensor",
            image_bytes,
        )

    def test_normalize_preset(self, image_bytes: bytes) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .normalize_preset(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize(
        "to_space", [c.value for c in ColorSpace if c.value != "rgb"]
    )
    def test_color_spaces(self, image_bytes: bytes, to_space: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .convert_color(from_space="rgb", to_space=to_space)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("dtype", [d.value for d in DType])
    def test_cast_dtypes(self, image_bytes: bytes, dtype: str) -> None:
        pipe = Pipeline().source("image_bytes").cast(dtype)
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("interpolation", ["nearest", "bilinear"])
    def test_rotate_interpolations(
        self, image_bytes: bytes, interpolation: str
    ) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .rotate(angle=30.0, interpolation=interpolation)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("border", ["replicate", "zero", "reflect"])
    def test_convolve_borders(self, image_bytes: bytes, border: str) -> None:
        kernel = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .convolve2d(kernel=kernel, border=border)
        )
        _run(pipe, "tensor", image_bytes)

    @pytest.mark.parametrize("mode", ["external", "all"])
    def test_extract_contour_modes(self, image_bytes: bytes, mode: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(1)
            .extract_contours(mode=mode)
        )
        _run(pipe, None, image_bytes)

    @pytest.mark.parametrize("method", ["none", "simple", "approx"])
    def test_extract_contour_methods(self, image_bytes: bytes, method: str) -> None:
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(1)
            .extract_contours(method=method)
        )
        _run(pipe, None, image_bytes)


@plugin_required
class TestFillRangeParamsAcceptExpressions:
    """Numeric fill/range params flow through Rust's expression-capable
    resolvers, so the Python builders must accept a ``pl.Expr`` end-to-end
    (aligning with ``pad(value)`` / ``histogram(bins)``)."""

    @pytest.fixture()
    def image_bytes(self, create_test_png: "Callable") -> bytes:
        return create_test_png(16, 12)

    def test_rotate_border_value_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes], "bg": [128.0]})
        pipe = Pipeline().source("image_bytes").rotate(30, border_value=pl.col("bg"))
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()
        assert out["r"].null_count() == 0

    def test_warp_affine_border_value_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes], "bg": [64.0]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .warp_affine(
                matrix=[1.0, 0.0, 2.0, 0.0, 1.0, 3.0],
                output_size=(16, 12),
                border_value=pl.col("bg"),
            )
        )
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()
        assert out["r"].null_count() == 0

    def test_histogram_range_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes], "lo": [0.0], "hi": [255.0]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=8, range=(pl.col("lo"), pl.col("hi")), output="counts")
        )
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink()).collect()
        assert out["r"].null_count() == 0

    def test_extract_contours_min_area_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes], "area": [1.0]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours(min_area=pl.col("area"))
        )
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink()).collect()
        # Contour extraction may legitimately yield empty rows; just assert the
        # expression-backed threshold executed without error.
        assert out.height == 1


class TestStructuralParamsRejectExpressions:
    """Structural params fix output shape/rank at planning time and must be
    literals. Passing a ``pl.Expr`` is rejected at build time (the Rust
    resolver also rejects a bound slot, as defense-in-depth)."""

    def test_reduce_axis_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").reduce("max", axis=pl.col("ax"))

    def test_reduce_argmax_axis_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").reduce_argmax(axis=pl.col("ax"))

    def test_perceptual_hash_size_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").perceptual_hash(hash_size=pl.col("hs"))

    def test_rotate_expand_rejects_expr(self) -> None:
        """``expand`` changes the output height/width, so it is structural."""
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").rotate(45, expand=pl.col("e"))

    def test_cast_dtype_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").cast(pl.col("dt"))

    def test_normalize_method_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").normalize(method=pl.col("m"))

    def test_histogram_output_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").histogram(output=pl.col("o"))

    def test_transpose_axes_rejects_expr(self) -> None:
        with pytest.raises(TypeError, match="structural"):
            Pipeline().source("image_bytes").transpose(axes=[pl.col("a"), 1, 2])


@plugin_required
class TestListParamElementsAcceptExpressions:
    """List-valued params keep a structural *length* but per-row *values*.

    The element count fixes a kernel size or channel count at planning time;
    the coefficients themselves resolve per row, element by element
    (the same encoding ``warp_affine``'s matrix has always used).
    """

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png()

    def test_convolve2d_kernel_elements_accept_expr(self, image_bytes: bytes) -> None:
        # Identity kernel where k == 0 (centre 1, rest 0); k != 0 adds neighbours.
        _assert_matches_per_row_literals(
            image_bytes,
            lambda k: (
                Pipeline()
                .source("image_bytes")
                .convolve2d(kernel=[k] * 4 + [1.0] + [k] * 4)
            ),
            [0.0, 1.0, 0.5],
            column="k",
        )

    def test_sharpen_strength_accepts_expr(self, image_bytes: bytes) -> None:
        """``sharpen`` builds its kernel from ``strength`` element-wise."""
        _assert_matches_per_row_literals(
            image_bytes,
            lambda s: Pipeline().source("image_bytes").sharpen(strength=s),
            [0.0, 2.0, 1.5],
            column="s",
        )

    def test_normalize_mean_std_elements_accept_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda m: (
                Pipeline()
                .source("image_bytes")
                .normalize_preset(mean=[m] * 3, std=[1.0, 1.0, 1.0])
            ),
            [0.0, 0.5, 0.25],
            column="m",
        )

    def test_channel_swap_order_elements_accept_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda i: Pipeline().source("image_bytes").channel_swap(order=[i, 1, 0]),
            [0, 2, 1],
            column="i",
        )

    def test_convolve2d_rejects_a_non_square_kernel(self) -> None:
        """The kernel *length* is checked at build, whatever its coefficients."""
        with pytest.raises(ValueError, match="square of an odd number"):
            Pipeline().source("image_bytes").convolve2d(kernel=[pl.col("k")] * 8)


@plugin_required
class TestEnumParamsAcceptExpressions:
    """Enums with no shape/rank/dtype effect resolve per row.

    Plan-time resolution (for an op's rules) gives each expression param a
    placeholder, so these also exercise ``ParamCtx::planning`` — if that path
    were broken, building the pipeline would fail before execution.
    """

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png()

    def test_resize_filter_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda f: (
                Pipeline().source("image_bytes").resize(height=7, width=5, filter=f)
            ),
            [f.value for f in FilterType],
            column="f",
        )

    def test_letterbox_filter_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda f: (
                Pipeline()
                .source("image_bytes")
                .letterbox(height=24, width=24, filter=f)
            ),
            ["nearest", "lanczos3"],
            column="f",
        )

    def test_convolve2d_border_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda b: (
                Pipeline().source("image_bytes").convolve2d(kernel=[1.0] * 9, border=b)
            ),
            ["replicate", "zero", "reflect"],
            column="b",
        )

    def test_dynamic_filter_keeps_shape_known_at_plan_time(self) -> None:
        """A dynamic filter must not erase the plan-time shape.

        Only the *dimensions* determine output geometry, so probing with the
        default filter still yields exact shape hints.
        """
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=7, width=5, filter=pl.col("f"))
        )
        assert planned(pipe).height == 7
        assert planned(pipe).width == 5

    def test_rotate_interpolation_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda i: Pipeline().source("image_bytes").rotate(33, interpolation=i),
            ["nearest", "bilinear"],
            column="i",
        )

    def test_warp_affine_interpolation_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda i: (
                Pipeline()
                .source("image_bytes")
                .warp_affine(
                    matrix=[1.0, 0.3, 2.0, 0.2, 1.0, 1.0],
                    output_size=(12, 16),
                    interpolation=i,
                )
            ),
            ["nearest", "bilinear"],
            column="i",
        )

    def test_pad_mode_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda m: (
                Pipeline()
                .source("image_bytes")
                .pad(top=2, bottom=2, left=2, right=2, mode=m)
            ),
            [m.value for m in PadMode],
            column="m",
        )

    def test_pad_to_size_position_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda p: (
                Pipeline()
                .source("image_bytes")
                .pad_to_size(height=20, width=20, position=p)
            ),
            [p.value for p in PadPosition],
            column="p",
        )

    def test_unknown_enum_value_errors_at_execution(self, image_bytes: bytes) -> None:
        """A per-row enum cannot be validated at build time, so Rust does it."""
        lf = pl.LazyFrame({"image": [image_bytes], "f": ["not-a-filter"]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=8, width=8, filter=pl.col("f"))
        )
        with pytest.raises(Exception, match='unknown FilterType "not-a-filter"'):
            lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()

    def test_wrong_dtype_for_enum_param_errors(self, image_bytes: bytes) -> None:
        """An integer column routed to an enum param must not silently default."""
        lf = pl.LazyFrame({"image": [image_bytes], "f": [3]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=8, width=8, filter=pl.col("f"))
        )
        with pytest.raises(Exception, match="String column"):
            lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()

    def test_literal_enum_still_validated_at_build_time(self) -> None:
        with pytest.raises(ValueError, match='unknown FilterType "bogus"'):
            Pipeline().source("image_bytes").resize(height=8, width=8, filter="bogus")


@plugin_required
class TestLetterboxFilterExposed:
    """``letterbox`` now exposes the ``filter`` Rust already read."""

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png()

    def test_filter_changes_output(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes]})
        near = (
            Pipeline()
            .source("image_bytes")
            .letterbox(height=32, width=32, filter="nearest")
        )
        lanc = Pipeline().source("image_bytes").letterbox(height=32, width=32)
        out = lf.with_columns(
            a=pl.col("image").cv.pipe(near).sink("tensor"),
            b=pl.col("image").cv.pipe(lanc).sink("tensor"),
        ).collect()
        assert out["a"].to_list() != out["b"].to_list()

    def test_default_filter_is_lanczos3(self, image_bytes: bytes) -> None:
        """The historical default must not change now that it is exposed."""
        lf = pl.LazyFrame({"image": [image_bytes]})
        default = Pipeline().source("image_bytes").letterbox(height=32, width=32)
        explicit = (
            Pipeline()
            .source("image_bytes")
            .letterbox(height=32, width=32, filter="lanczos3")
        )
        out = lf.with_columns(
            a=pl.col("image").cv.pipe(default).sink("tensor"),
            b=pl.col("image").cv.pipe(explicit).sink("tensor"),
        ).collect()
        assert out["a"].to_list() == out["b"].to_list()


@plugin_required
class TestRotateAndScaleAcceptsExpressions:
    """``rotate_and_scale`` takes expressions; the engine builds each row's matrix."""

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png(16, 16)

    def test_angle_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes, image_bytes], "a": [0.0, 90.0]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .rotate_and_scale(angle=pl.col("a"), center=(8, 8), output_size=(16, 16))
        )
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()
        values = out["r"].to_list()
        assert values[0] != values[1]

    def test_literal_path_matches_expression_path(self, image_bytes: bytes) -> None:
        """The float and expression paths compute the same matrix."""
        lf = pl.LazyFrame({"image": [image_bytes], "a": [30.0]})
        lit = (
            Pipeline()
            .source("image_bytes")
            .rotate_and_scale(angle=30.0, center=(8, 8), output_size=(16, 16))
        )
        dyn = (
            Pipeline()
            .source("image_bytes")
            .rotate_and_scale(angle=pl.col("a"), center=(8, 8), output_size=(16, 16))
        )
        out = lf.with_columns(
            a=pl.col("image").cv.pipe(lit).sink("tensor"),
            b=pl.col("image").cv.pipe(dyn).sink("tensor"),
        ).collect()
        assert out["a"].to_list() == out["b"].to_list()


@plugin_required
class TestContourSourceFillAcceptsExpressions:
    """Contour-source fill/background match the identical `rasterize` params."""

    def test_fill_value_accepts_expr(self) -> None:
        square = {
            "exterior": [
                {"x": 1.0, "y": 1.0},
                {"x": 8.0, "y": 1.0},
                {"x": 8.0, "y": 8.0},
                {"x": 1.0, "y": 8.0},
            ],
            "holes": [],
            "is_closed": True,
        }
        lf = pl.LazyFrame({"c": [square, square], "fv": [100, 200]})
        pipe = (
            Pipeline()
            .source("contour")
            .rasterize(width=10, height=10, fill_value=pl.col("fv"))
        )
        out = lf.with_columns(r=pl.col("c").cv.pipe(pipe).sink("tensor")).collect()
        values = out["r"].to_list()
        assert values[0] != values[1]


@plugin_required
class TestFlagParamsAcceptExpressions:
    """Non-structural boolean flags resolve per row.

    These were declared per-row in Rust before the Python builders emitted
    anything but a literal, leaving the per-row flag reader unreachable and the
    docs claiming a capability that did not exist.
    """

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png()

    def test_convolve2d_normalize_accepts_expr(self, image_bytes: bytes) -> None:
        _assert_matches_per_row_literals(
            image_bytes,
            lambda n: (
                Pipeline()
                .source("image_bytes")
                .convolve2d(kernel=[1.0] * 9, normalize=n)
            ),
            [True, False],
            column="n",
        )

    def test_pipeline_area_signed_accepts_expr(self, image_bytes: bytes) -> None:
        """`Pipeline.area` accepts the flag its namespace twin accepts.

        Extracted contours all share a winding, so signed and absolute area
        agree here; the value-level per-row proof is
        `test_area_signed_flag_is_per_row` in `test_expression_params.py`,
        which builds a clockwise square by hand. What this pins is that the
        builder emits an expression and execution resolves it without error —
        the combination that used to raise `TypeError` at build time.
        """
        lf = pl.LazyFrame({"image": [image_bytes, image_bytes], "s": [True, False]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .area(signed=pl.col("s"))
        )
        assert ops_of(pipe)[-1].params["signed"] == EXPR
        out = lf.with_columns(r=pl.col("image").cv.pipe(pipe).sink()).collect()
        assert out.height == 2

    def test_apply_mask_invert_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame({"image": [image_bytes, image_bytes], "inv": [True, False]})
        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes").grayscale())
        mask = pl.col("image").cv.pipe(
            Pipeline().source("image_bytes").grayscale().threshold(128)
        )
        out = (
            lf.with_columns(r=img.apply_mask(mask, invert=pl.col("inv")).sink("tensor"))
            .collect()["r"]
            .to_list()
        )
        assert out[0] != out[1], "invert did not vary per row"


@plugin_required
class TestExtractContoursAndLabelReduceEnums:
    """The contour-domain enums the CHANGELOG claims, actually exercised."""

    @pytest.fixture()
    def image_bytes(self) -> bytes:
        return _patterned_png(24, 24)

    def _contours(self, mode: object, method: object) -> Pipeline:
        return (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours(mode=mode, method=method)
        )

    def test_extract_contours_mode_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame(
            {"image": [image_bytes, image_bytes], "m": ["external", "all"]}
        )
        dynamic = (
            lf.with_columns(
                r=pl.col("image").cv.pipe(self._contours(pl.col("m"), "simple")).sink()
            )
            .collect()["r"]
            .to_list()
        )
        for i, mode in enumerate(["external", "all"]):
            one = pl.LazyFrame({"image": [image_bytes]})
            expected = (
                one.with_columns(
                    r=pl.col("image").cv.pipe(self._contours(mode, "simple")).sink()
                )
                .collect()["r"]
                .to_list()[0]
            )
            assert dynamic[i] == expected, f"row {i} (mode={mode}) mismatched"

    def test_extract_contours_method_accepts_expr(self, image_bytes: bytes) -> None:
        lf = pl.LazyFrame(
            {"image": [image_bytes, image_bytes], "m": ["none", "simple"]}
        )
        dynamic = (
            lf.with_columns(
                r=pl.col("image")
                .cv.pipe(self._contours("external", pl.col("m")))
                .sink()
            )
            .collect()["r"]
            .to_list()
        )
        for i, method in enumerate(["none", "simple"]):
            one = pl.LazyFrame({"image": [image_bytes]})
            expected = (
                one.with_columns(
                    r=pl.col("image").cv.pipe(self._contours("external", method)).sink()
                )
                .collect()["r"]
                .to_list()[0]
            )
            assert dynamic[i] == expected, f"row {i} (method={method}) mismatched"

    def test_pipeline_label_reduce_enums_accept_expr(self, image_bytes: bytes) -> None:
        contours = pl.col("image").cv.pipe(
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
        )
        lf = pl.LazyFrame({"image": [image_bytes, image_bytes], "r": ["max", "mean"]})

        def build(reduction: object) -> pl.Expr:
            pipe = (
                Pipeline()
                .source("image_bytes")
                .grayscale()
                .label_reduce(
                    contours=contours.sink(),
                    reduction=reduction,
                )
            )
            return pl.col("image").cv.pipe(pipe).sink()

        dynamic = lf.with_columns(out=build(pl.col("r"))).collect()["out"].to_list()
        for i, reduction in enumerate(["max", "mean"]):
            one = pl.LazyFrame({"image": [image_bytes]})
            expected = (
                one.with_columns(out=build(reduction)).collect()["out"].to_list()[0]
            )
            assert dynamic[i] == expected, f"row {i} (reduction={reduction}) mismatched"

    def test_contour_namespace_label_reduce_enums_accept_expr(
        self, image_bytes: bytes
    ) -> None:
        """`.contour.label_reduce` matches `Pipeline.label_reduce`'s capability."""
        cset = (
            pl.col("image")
            .cv.pipe(
                Pipeline()
                .source("image_bytes")
                .grayscale()
                .threshold(128)
                .extract_contours()
            )
            .sink()
        )
        img = (
            pl.col("image")
            .cv.pipe(Pipeline().source("image_bytes", dtype="u8").grayscale())
            .sink("list")
        )
        lf = pl.LazyFrame({"image": [image_bytes, image_bytes], "r": ["max", "mean"]})
        base = lf.with_columns(c=cset, i=img).collect()

        dynamic = (
            base.lazy()
            .with_columns(
                s=pl.col("c").contour.label_reduce(pl.col("i"), reduction=pl.col("r"))
            )
            .collect()["s"]
            .to_list()
        )
        for i, reduction in enumerate(["max", "mean"]):
            expected = (
                base[i]
                .lazy()
                .with_columns(
                    s=pl.col("c").contour.label_reduce(pl.col("i"), reduction=reduction)
                )
                .collect()["s"]
                .to_list()[0]
            )
            assert dynamic[i] == expected, f"row {i} (reduction={reduction}) mismatched"


@plugin_required
class TestInputSlotsAreValidated:
    """A geometry call's arguments must account for every extra input.

    A per-row kwarg is `{"$slot": n}`, naming its input by position. Both
    failure modes were silent or violent before: an index past the end panicked
    on a raw `inputs[idx]`, and an input no kwarg reads dropped that operand
    and computed a quietly wrong result.
    """

    SQUARE = {
        "exterior": [
            {"x": 0.0, "y": 0.0},
            {"x": 10.0, "y": 0.0},
            {"x": 10.0, "y": 10.0},
            {"x": 0.0, "y": 10.0},
        ],
        "holes": [],
        "is_closed": True,
    }

    def _call(self, kwargs: dict, args: list) -> pl.Expr:
        from polars_cv import _plugin

        return _plugin.call(
            "contour_normalize",
            args=[pl.col("c"), *args],
            kwargs={
                "args": {"width": 10.0, "height": 10.0, **kwargs},
                "on_null": "raise",
                "on_error": "raise",
            },
        )

    def test_unclaimed_extra_input_is_rejected(self) -> None:
        lf = pl.LazyFrame({"c": [self.SQUARE], "w": [10.0]})
        with pytest.raises(Exception, match="exactly once"):
            lf.with_columns(n=self._call({}, [pl.col("w")])).collect()

    def test_out_of_range_slot_is_rejected(self) -> None:
        lf = pl.LazyFrame({"c": [self.SQUARE], "w": [10.0]})
        with pytest.raises(Exception, match="'width' reads input 7"):
            lf.with_columns(
                n=self._call({"width": {"$slot": 7}}, [pl.col("w")])
            ).collect()

    def test_the_name_keyed_slot_map_is_refused(self) -> None:
        """`input_slots` was the name→index map the typed kwargs replaced."""
        lf = pl.LazyFrame({"c": [self.SQUARE], "w": [10.0]})
        with pytest.raises(Exception, match="input_slots"):
            lf.with_columns(
                n=self._call({"input_slots": {"width": 1}}, [pl.col("w")])
            ).collect()


def test_label_reduce_contours_must_be_an_expression() -> None:
    """``label_reduce(contours=)`` is an operand column, never a value.

    The step reads the whole row's contour list out of that input column, so a
    literal has nowhere to go: it must be refused while the pipeline is built,
    naming the parameter, not reach execution as a bogus slot.
    """
    pipe = Pipeline().source("image_bytes").grayscale()
    for literal in ([[(0, 0), (1, 0), (1, 1)]], "contours", 3):
        with pytest.raises(TypeError, match=r"contours.*Polars expression"):
            pipe.label_reduce(contours=literal)  # type: ignore[arg-type]
