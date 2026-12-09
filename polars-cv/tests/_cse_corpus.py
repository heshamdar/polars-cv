"""The sharing corpus: what each graph costs a row, and what it returns.

Common-subexpression elimination moved from Python into the Rust planner
(``graph::optimize``), and gains new kinds of sharing there. This corpus is
what makes each step checkable: for a set of graphs covering every kind of
sharing done, and the near misses that must stay apart, it records

- ``work`` — how many decodes, ops and nodes one row runs with every pass on,
  and ``as_written`` — the same with every pass off;
- ``outputs`` — a fingerprint of every output of every row.

``test_cse_corpus.py`` requires each later commit to reproduce it, with the
passes on and off. An implementation that shares less shows as more work, one
that shares wrongly as a changed output. Re-record with
``scripts/gen_cse_corpus.py`` only when a change is *meant* to alter what is
shared; the fixture diff is the review.

``work`` is read from the serialized graph, where a node is one unit of
execution per row. When the wire stops carrying nodes, :func:`work` is the one
place that changes: the counts keep their meaning (decodes and ops run per
row).
"""

from __future__ import annotations

from typing import Any, Callable

import polars as pl

from polars_cv import LazyPipelineExpr, Pipeline, this
from tests._golden_cases import fingerprint
from tests.conftest import make_image_png

Built = "tuple[LazyPipelineExpr, Any]"

U8 = Pipeline().source("image_bytes", dtype="u8")


def frame() -> pl.DataFrame:
    """Three rows: two image columns and the per-row parameters the cases read."""
    images = [make_image_png(24, 28, 3, seed=s) for s in (1, 2, 3)]
    return pl.DataFrame(
        {
            "image": images,
            "other": images[::-1],
            "w1": pl.Series([8, 10, 12], dtype=pl.UInt32),
            "w2": pl.Series([8, 9, 12], dtype=pl.UInt32),
            "t": pl.Series([60, 120, 200], dtype=pl.UInt8),
        }
    )


def _img() -> Any:
    return pl.col("image").cv


def _decode() -> LazyPipelineExpr:
    return _img().pipe(U8)


def _tensors(*names: str) -> dict[str, str]:
    return dict.fromkeys(names, "tensor")


# --- The cases ---------------------------------------------------------------


def _linear_chain() -> Built:
    return _decode().grayscale().blur(1.0).threshold(10), "tensor"


def _branches_sharing_only_the_decode() -> Built:
    a = _img().pipe(U8.grayscale()).alias("a")
    b = _img().pipe(U8.blur(1.0)).alias("b")
    c = _img().pipe(U8).alias("c")
    return a.merge_pipe(b, c), _tensors("a", "b", "c")


def _a_prefix_two_of_three_share() -> Built:
    small = U8.resize(height=8, width=8)
    a = _img().pipe(small.grayscale()).alias("a")
    b = _img().pipe(small.blur(1.0)).alias("b")
    c = _img().pipe(U8.flip_h()).alias("c")
    return a.merge_pipe(b, c), _tensors("a", "b", "c")


def _siblings_below_a_node() -> Built:
    gray = _decode().pipe(Pipeline().grayscale())
    x = gray.pipe(Pipeline().blur(1.0).threshold(10)).alias("x")
    y = gray.pipe(Pipeline().blur(1.0).canny()).alias("y")
    return x.merge_pipe(y), _tensors("x", "y")


def _duplicates_all_the_way_down() -> Built:
    def branch(alias: str) -> LazyPipelineExpr:
        return (
            _decode()
            .pipe(Pipeline().grayscale())
            .pipe(Pipeline().blur(1.0))
            .alias(alias)
        )

    return branch("a").merge_pipe(branch("b")), {"a": "tensor", "b": "png"}


def _an_op_reading_duplicate_operands() -> Built:
    def brightest(alias: str) -> LazyPipelineExpr:
        gray = _decode().pipe(Pipeline().grayscale())
        blurred = _decode().pipe(Pipeline().blur(1.0).grayscale())
        return gray.maximum(blurred).alias(alias)

    return brightest("a").merge_pipe(brightest("b")), _tensors("a", "b")


def _inputs_that_must_stay_apart() -> Built:
    a = _img().pipe(U8.resize(height=8, width=pl.col("w1"))).alias("a")
    b = _img().pipe(U8.resize(height=8, width=pl.col("w2"))).alias("b")
    c = pl.col("other").cv.pipe(U8.resize(height=8, width=8)).alias("c")
    d = _img().pipe(Pipeline().source("image_bytes").resize(height=8, width=8))
    return a.merge_pipe(b, c, d.alias("d")), _tensors("a", "b", "c", "d")


def _the_same_per_row_parameter() -> Built:
    small = U8.resize(height=8, width=pl.col("w1"))
    a = _img().pipe(small.grayscale()).alias("a")
    b = _img().pipe(small.invert()).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _an_output_that_is_also_an_operand() -> Built:
    gray = _decode().grayscale().alias("gray")
    edges = gray.blur(1.0).canny()
    both = edges.maximum(gray.threshold(100)).alias("both")
    return both.merge_pipe(gray), _tensors("both", "gray")


def _a_diamond() -> Built:
    gray = _img().pipe(U8.grayscale())
    left = gray.pipe(Pipeline().blur(1.0))
    right = gray.pipe(Pipeline().invert())
    return left.maximum(right).alias("out"), _tensors("out")


def _an_op_reading_its_own_input() -> Built:
    gray = _img().pipe(U8.grayscale())
    return gray.maximum(gray).alias("out"), _tensors("out")


def _one_value_in_two_formats() -> Built:
    raw = _img().pipe(U8.grayscale()).alias("raw")
    png = _img().pipe(U8.grayscale()).alias("png")
    return raw.merge_pipe(png), {"raw": "tensor", "png": "png"}


def _equal_after_identity_elimination() -> Built:
    a = _img().pipe(U8.cast("u8").grayscale()).alias("a")
    b = _img().pipe(U8.grayscale()).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _equal_after_crop_pushdown() -> Built:
    crop = {"top": 1, "left": 1, "height": 4, "width": 4}
    a = _img().pipe(U8.invert().crop(**crop)).alias("a")
    b = _img().pipe(U8.crop(**crop).invert()).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _either_way(op: str, pipe: Pipeline) -> Built:
    """``a <op> b`` and ``b <op> a`` over two columns, each through ``pipe``."""
    a, b = _img().pipe(pipe), pl.col("other").cv.pipe(pipe)
    ab = getattr(a, op)(b).alias("ab")
    ba = getattr(b, op)(a).alias("ba")
    return ab.merge_pipe(ba), _tensors("ab", "ba")


def _masks_combined_either_way() -> Built:
    # A bitwise op takes integers only, so it commutes whatever the dtype.
    return _either_way("bitwise_and", U8.grayscale().threshold(100))


def _an_integer_sum_either_way() -> Built:
    return _either_way("add", U8.grayscale())


def _a_float_sum_either_way() -> Built:
    # Not shared: two NaNs add to the first one's payload.
    return _either_way("add", U8.grayscale().cast("f32"))


def _a_sum_of_unknown_dtype_either_way() -> Built:
    # Not shared: the decode may be float, and nothing says it is not.
    return _either_way("add", Pipeline().source("image_bytes").grayscale())


def _a_difference_either_way() -> Built:
    return _either_way("subtract", U8.grayscale())


def _a_size_from_this_and_its_literal() -> Built:
    small = U8.resize(height=8, width=8)
    a = _img().pipe(small.crop(height=this.height // 2, width=8)).alias("a")
    b = _img().pipe(small.crop(height=4, width=8)).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _a_default_written_out() -> Built:
    a = _img().pipe(U8.resize(height=8, width=8)).alias("a")
    b = _img().pipe(U8.resize(height=8, width=8, filter="lanczos3")).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _a_window_after_a_filter() -> Built:
    # The filter runs on the window, grown by its reach.
    return _decode().blur(1.0).crop(top=8, left=9, height=6, width=7), "tensor"


def _a_window_after_two_filters() -> Built:
    gray = U8.grayscale().blur(1.0).erode(ksize=3)
    return _img().pipe(gray.crop(top=0, left=10, height=5, width=8)), "tensor"


def _two_windows_after_a_shared_filter() -> Built:
    # The filter is one value with two readers: it stays whole and shared.
    blurred = _decode().blur(1.0)
    a = blurred.crop(top=2, left=2, height=6, width=6).alias("a")
    b = blurred.crop(top=12, left=14, height=6, width=6).alias("b")
    return a.merge_pipe(b), _tensors("a", "b")


def _a_filter_between_two_windows() -> Built:
    # The filter reads what the second window needs of the first.
    pipe = U8.crop(top=2, left=2, height=20, width=20).blur(1.0)
    return _img().pipe(pipe.crop(top=8, left=8, height=6, width=6)), "tensor"


def _a_window_the_filter_already_fits() -> Built:
    # The grown window would keep all the first window kept: nothing to add.
    pipe = U8.crop(top=2, left=2, height=12, width=12).blur(1.0)
    return _img().pipe(pipe.crop(top=3, left=3, height=6, width=6)), "tensor"


def _branching_and_rejoining() -> Built:
    base = U8.resize_max(16)
    bright = _img().pipe(base.grayscale().channel_select(0).threshold(pl.col("t")))
    dark = _img().pipe(base.grayscale().channel_select(0).threshold(40))
    outline = bright.maximum(dark).pipe(
        Pipeline().extract_contours().largest().convex_hull()
    )
    photo = _img().pipe(base)
    alpha = outline.rasterize(shape=photo, supersample=2).channel_select(0)
    r, g, b = (photo.channel_select(i) for i in range(3))
    cut = r.channel_merge(g, b, alpha).alias("cut")
    expr = cut.merge_pipe(outline.area().alias("area"), photo.alias("photo"))
    return expr, {"cut": "png", "area": None, "photo": "tensor"}


def _three_outputs_of_one_preprocess() -> Built:
    """The shape measured in the 2026-11 review (400 ms shared, 782 ms not):
    one decode and resize, three outputs below it."""
    base = U8.resize(height=16, width=16)
    a = _img().pipe(base).alias("rgb")
    b = _img().pipe(base.grayscale()).alias("gray")
    c = _img().pipe(base.blur(1.0)).alias("blur")
    return a.merge_pipe(b, c), _tensors("rgb", "gray", "blur")


def _tree(collected: "tuple[str, ...]") -> Callable[[], Built]:
    """A tree of aliased branches of which only ``collected`` are outputs."""

    def build() -> Built:
        gray = _img().pipe(U8.grayscale()).alias("gray")
        blurred = gray.pipe(Pipeline().blur(1.0)).alias("blurred")
        edges = blurred.pipe(Pipeline().canny()).alias("edges")
        dilated = edges.pipe(Pipeline().dilate(ksize=3)).alias("dilated")
        inverted = gray.pipe(Pipeline().invert()).alias("inverted")
        flipped = inverted.pipe(Pipeline().flip_h()).alias("flipped")
        both = dilated.maximum(flipped).alias("both")
        rgb = _img().pipe(U8.flip_v()).alias("rgb")
        tree = {
            "gray": gray,
            "blurred": blurred,
            "edges": edges,
            "dilated": dilated,
            "inverted": inverted,
            "flipped": flipped,
            "both": both,
            "rgb": rgb,
        }
        first, *rest = (tree[name] for name in collected)
        return first.merge_pipe(*rest, both, rgb), _tensors(*collected)

    return build


_ALL = ("gray", "blurred", "edges", "dilated", "inverted", "flipped", "both", "rgb")

CASES: "dict[str, Callable[[], Built]]" = {
    "linear_chain": _linear_chain,
    "branches_sharing_only_the_decode": _branches_sharing_only_the_decode,
    "a_prefix_two_of_three_share": _a_prefix_two_of_three_share,
    "siblings_below_a_node": _siblings_below_a_node,
    "duplicates_all_the_way_down": _duplicates_all_the_way_down,
    "an_op_reading_duplicate_operands": _an_op_reading_duplicate_operands,
    "inputs_that_must_stay_apart": _inputs_that_must_stay_apart,
    "the_same_per_row_parameter": _the_same_per_row_parameter,
    "an_output_that_is_also_an_operand": _an_output_that_is_also_an_operand,
    "a_diamond": _a_diamond,
    "an_op_reading_its_own_input": _an_op_reading_its_own_input,
    "one_value_in_two_formats": _one_value_in_two_formats,
    "equal_after_identity_elimination": _equal_after_identity_elimination,
    "equal_after_crop_pushdown": _equal_after_crop_pushdown,
    "masks_combined_either_way": _masks_combined_either_way,
    "an_integer_sum_either_way": _an_integer_sum_either_way,
    "a_float_sum_either_way": _a_float_sum_either_way,
    "a_sum_of_unknown_dtype_either_way": _a_sum_of_unknown_dtype_either_way,
    "a_difference_either_way": _a_difference_either_way,
    "a_size_from_this_and_its_literal": _a_size_from_this_and_its_literal,
    "a_default_written_out": _a_default_written_out,
    "a_window_after_a_filter": _a_window_after_a_filter,
    "a_window_after_two_filters": _a_window_after_two_filters,
    "two_windows_after_a_shared_filter": _two_windows_after_a_shared_filter,
    "a_filter_between_two_windows": _a_filter_between_two_windows,
    "a_window_the_filter_already_fits": _a_window_the_filter_already_fits,
    "branching_and_rejoining": _branching_and_rejoining,
    "three_outputs_of_one_preprocess": _three_outputs_of_one_preprocess,
    "tree/both": _tree(("both",)),
    "tree/both+blurred+inverted": _tree(("both", "blurred", "inverted")),
    "tree/edges+flipped": _tree(("edges", "flipped")),
    "tree/all": _tree(_ALL),
}


# --- What is recorded --------------------------------------------------------


def work(expr: LazyPipelineExpr, fmt: Any, opt_flags: Any) -> dict[str, int]:
    """Decodes, ops and nodes one row runs for ``expr.sink(fmt)``."""
    nodes = expr.graph(fmt, opt_flags=opt_flags)._to_dict()["nodes"].values()
    return {
        "decodes": sum("decode" in node["input"] for node in nodes),
        "ops": sum(len(node["ops"]) for node in nodes),
        "nodes": len(nodes),
    }


def outputs(expr: LazyPipelineExpr, fmt: Any, opt_flags: Any) -> dict[str, list]:
    """Every output's fingerprint per row, keyed by output name."""
    out = frame().lazy().select(o=expr.sink(fmt, opt_flags=opt_flags)).collect()
    if isinstance(fmt, dict):
        out = out.unnest("o")
    return {name: [fingerprint(v) for v in out[name].to_list()] for name in out.columns}


def record(case_id: str) -> dict[str, Any]:
    expr, fmt = CASES[case_id]()
    return {
        "work": work(expr, fmt, True),
        "as_written": work(expr, fmt, False),
        "outputs": outputs(expr, fmt, True),
    }
