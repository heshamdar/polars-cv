"""Random pipeline graphs, for comparing a graph as written with what the
optimizer makes of it.

:func:`build` turns a seed into a graph: a few decodes of two image columns,
grown one op at a time into a DAG (each new value reads a random earlier one,
so prefixes are shared, branch and rejoin), with one to four of the values as
outputs. The ops are chosen to give every logical pass something to do:
windows after pointwise ops and after filters, redundant and no-op steps,
equal work written twice, per-row parameters and
``this``. Beside those, :data:`MORE_STEPS` draws thinly from the rest of the
catalogue (borders, global ops a window must not cross, geometry, channels),
each alone and before a window.

Two rows have a null image, one in each column, so every graph also shows
what a null input, and a null operand of a binary op, does to the row.

The generator tracks each value's size, channels and dtype so that most
graphs run; one that does not must fail the same way optimized or not, which
the test also holds.

Deterministic: a seed is a graph, so a failure is reproduced by its seed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any, Callable

import polars as pl

from polars_cv import LazyPipelineExpr, Pipeline, Sink, this
from tests.conftest import make_image_png

#: Every row's image size: one size, so the generator can keep windows inside.
H, W = 40, 36


#: What a failing or null row does, for :func:`build`: nothing set, then each
#: setting a graph can carry.
POLICIES: "list[dict[str, str]]" = [
    {},
    {"on_error": "null_with_message"},
    {"on_error": "null", "on_null_param": "null"},
    {"on_null_param": "null"},
]


def frame(rough: bool = False) -> pl.DataFrame:
    """The rows every graph runs on. ``rough``: rows the graphs are not built
    for, so that steps fail and parameters are null on some rows and not on
    others: two smaller images (a window inside the others lies outside
    them, and a binary op's operands differ in shape) and a null in two
    parameter columns."""
    sizes = [(H, W)] * 5
    if rough:
        sizes[2], sizes[4] = (24, 20), (12, 12)
    images: list[bytes | None] = [
        make_image_png(h, w, 3, seed=s)
        for (h, w), s in zip(sizes, (11, 12, 13, 14, 15), strict=True)
    ]
    other = images[::-1]
    images[1], other[3] = None, None
    gain: list[float | None] = [0.5, 1.0, 1.75, 1.25, 0.8]
    off: list[int | None] = [1, 2, 3, 0, 2]
    if rough:
        # On rows with a smaller image, so a null parameter also meets a
        # step before it that failed.
        gain[2], off[4] = None, None
    return pl.DataFrame(
        {
            "image": images,
            "other": other,
            "gain": pl.Series(gain, dtype=pl.Float64),
            "level": pl.Series([40, 128, 220, 90, 10], dtype=pl.UInt8),
            "mirror": pl.Series([True, False, True, False, True]),
            "off": pl.Series(off, dtype=pl.Int64),
            "angle": pl.Series([0.0, 10.0, 33.0, 90.0, 180.0]),
        }
    )


@dataclass(frozen=True)
class Value:
    """One value of the graph and what the generator knows of it."""

    expr: LazyPipelineExpr
    h: int
    w: int
    c: int
    dtype: str  # "u8" or "f32"


Step = Callable[[random.Random, Value], "Value | None"]


def _window(rng: random.Random, v: Value) -> "tuple[int, int, int, int] | None":
    if v.h < 6 or v.w < 6:
        return None
    height, width = rng.randint(2, v.h - 2), rng.randint(2, v.w - 2)
    top, left = rng.randint(0, v.h - height), rng.randint(0, v.w - width)
    return top, left, height, width


def _crop(rng: random.Random, v: Value) -> "Value | None":
    at = _window(rng, v)
    if at is None:
        return None
    top, left, height, width = at
    expr = v.expr.crop(top=top, left=left, height=height, width=width)
    return replace(v, expr=expr, h=height, w=width)


def _crop_to_end(rng: random.Random, v: Value) -> "Value | None":
    if v.h < 6 or v.w < 6:
        return None
    top, left = rng.randint(0, v.h - 3), rng.randint(0, v.w - 3)
    return replace(v, expr=v.expr.crop(top=top, left=left), h=v.h - top, w=v.w - left)


def _crop_clip(rng: random.Random, v: Value) -> "Value | None":
    if v.h < 6 or v.w < 6:
        return None
    top, left = rng.randint(-4, v.h - 3), rng.randint(-4, v.w - 3)
    height, width = rng.randint(3, v.h + 4), rng.randint(3, v.w + 4)
    lo_t, lo_l = max(top, 0), max(left, 0)
    hi_t, hi_l = min(top + height, v.h), min(left + width, v.w)
    if hi_t <= lo_t or hi_l <= lo_l:
        return None
    expr = v.expr.crop_clip(top=top, left=left, height=height, width=width)
    return replace(v, expr=expr, h=hi_t - lo_t, w=hi_l - lo_l)


def _crop_this(rng: random.Random, v: Value) -> "Value | None":
    if v.h < 8:
        return None
    return replace(v, expr=v.expr.crop(height=this.height // 2), h=v.h // 2)


def _crop_row(rng: random.Random, v: Value) -> "Value | None":
    """A window placed per row (``off`` is 0 to 3)."""
    if v.h < 10 or v.w < 10:
        return None
    height, width = rng.randint(2, v.h - 6), rng.randint(2, v.w - 6)
    top, left = pl.col("off") * rng.randint(0, 2), pl.col("off")
    expr = v.expr.crop(top=top, left=left, height=height, width=width)
    return replace(v, expr=expr, h=height, w=width)


def _full_frame_crop(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.crop(top=0, left=0, height=v.h, width=v.w))


def _zero_pad(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.pad(top=0, bottom=0, left=0, right=0))


def _same_cast(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.cast(v.dtype))


def _pad(rng: random.Random, v: Value) -> Value:
    t, b, left, r = (rng.randint(0, 3) for _ in range(4))
    # Both zeros: two pads that differ only in the sign are two values.
    value = rng.choice([7, 0.0, -0.0])
    expr = v.expr.pad(top=t, bottom=b, left=left, right=r, value=value)
    return replace(v, expr=expr, h=v.h + t + b, w=v.w + left + r)


def _grayscale(rng: random.Random, v: Value) -> "Value | None":
    if v.c != 3:
        return None
    return replace(v, expr=v.expr.grayscale(), c=1)


def _invert(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.invert())


def _to_f32(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.cast("f32"), dtype="f32")


def _to_u8(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.cast("u8"), dtype="u8")


def _scale(rng: random.Random, v: Value) -> "Value | None":
    if v.dtype != "f32":
        return None
    factor: Any = rng.choice([0.5, 1.5, pl.col("gain")])
    return replace(v, expr=v.expr.scale(factor))


def _clamp(rng: random.Random, v: Value) -> "Value | None":
    if v.dtype != "f32":
        return None
    return replace(v, expr=v.expr.clamp(10.0, 200.0))


def _threshold(rng: random.Random, v: Value) -> "Value | None":
    if v.dtype != "u8" or v.c != 1:
        return None
    level: Any = rng.choice([100, 128, pl.col("level")])
    return replace(v, expr=v.expr.threshold(level))


def _flip(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=rng.choice([v.expr.flip_h, v.expr.flip_v])())


def _flip_some_rows(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.flip_h(when=pl.col("mirror")))


def _transpose(rng: random.Random, v: Value) -> Value:
    axes = [1, 0, 2] if v.c in (1, 3) else [1, 0]
    return replace(v, expr=v.expr.transpose(axes=axes), h=v.w, w=v.h)


def _resize(rng: random.Random, v: Value) -> Value:
    h, w = rng.choice([(16, 16), (24, 20), (v.h, v.w)])
    return replace(v, expr=v.expr.resize(height=h, width=w), h=h, w=w)


def _blur(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.blur(rng.choice([0.6, 1.0, 1.7])))


def _morphology(rng: random.Random, v: Value) -> Value:
    op = rng.choice([v.expr.erode, v.expr.dilate])
    return replace(v, expr=op(ksize=rng.choice([3, 5]), iterations=rng.choice([1, 2])))


def _median(rng: random.Random, v: Value) -> Value:
    side = rng.choice([3, 5])
    return replace(v, expr=v.expr.rank_filter(height=side, width=side))


def _sobel(rng: random.Random, v: Value) -> "Value | None":
    if v.c != 1:
        return None
    return replace(v, expr=v.expr.sobel(axis=rng.choice(["x", "y"])))


def _then_a_window(*before: Step) -> Step:
    """``before`` in turn and then a window, as one step: nothing else can
    read the values in between, so the window has a run to move through."""

    def step(rng: random.Random, v: Value) -> "Value | None":
        made: "Value | None" = v
        for each in before:
            made = each(rng, made) if made is not None else None
        if made is None:
            return None
        windows = [_crop, _crop, _crop_clip, _crop_to_end, _crop_row]
        return rng.choice(windows)(rng, made)

    step.__name__ = "+".join(b.__name__.lstrip("_") for b in before) + "+window"
    return step


def _many_blurs(rng: random.Random, v: Value) -> Value:
    """A run of filters longer than a few rounds of the passes cross."""
    expr = v.expr
    for _ in range(rng.randint(14, 20)):
        expr = expr.blur(0.5)
    return replace(v, expr=expr)


def _blur_this(rng: random.Random, v: Value) -> Value:
    return replace(v, expr=v.expr.blur(this.width / 30))


#: ``name(rng, value) -> (expression, what changes of the value)`` or ``None``.
More = Callable[
    [random.Random, Value], "tuple[LazyPipelineExpr, dict[str, Any]] | None"
]

_PARAM: Any = pl.col("gain")
_BORDERS = ["replicate", "reflect", "constant", "wrap"]
_UNARY = ["abs", "ceil", "floor", "round", "sign", "sqrt", "square", "neg", "relu"]

MORE: "dict[str, More]" = {
    "add_constant": lambda r, v: (
        v.expr.add_constant(r.choice([0.0, 3.0, _PARAM])),
        {},
    ),
    "unary": lambda r, v: (getattr(v.expr, r.choice(_UNARY))(), {}),
    "contrast": lambda r, v: (v.expr.adjust_contrast(r.choice([1.0, 1.3, _PARAM])), {}),
    "gamma": lambda r, v: (v.expr.adjust_gamma(r.choice([1.0, 0.7, _PARAM])), {}),
    "clamp_min": lambda r, v: (v.expr.clamp_min(r.choice([20.0, _PARAM])), {}),
    "canny": lambda r, v: (
        (v.expr.canny(low_threshold=30.0, high_threshold=100.0), {})
        if (v.c, v.dtype) == (1, "u8")
        else None
    ),
    "convolve2d": lambda r, v: (
        v.expr.convolve2d(
            [r.choice([0.0, 1.0, 2.0, -1.0]) for _ in range(9)],
            normalize=r.choice([False, True]),
            border=r.choice(_BORDERS),
        ),
        {},
    ),
    "sharpen": lambda r, v: (v.expr.sharpen(strength=r.choice([0.5, _PARAM])), {}),
    "crop_pad": lambda r, v: (
        v.expr.crop_pad(top=-2, left=r.randint(-3, 3), height=v.h, width=v.w + 2),
        {"w": v.w + 2},
    ),
    "crop_at_a_column": lambda r, v: (
        (
            v.expr.crop(
                top=pl.col("off"), left=pl.col("off"), height=v.h - 4, width=v.w - 4
            ),
            {"h": v.h - 4, "w": v.w - 4},
        )
        if min(v.h, v.w) >= 8
        else None
    ),
    "distance_transform": lambda r, v: (
        (v.expr.distance_transform(), {"dtype": "f32"}) if v.c == 1 else None
    ),
    "equalize_histogram": lambda r, v: (
        (v.expr.equalize_histogram(), {}) if v.dtype == "u8" else None
    ),
    "morphology_gradient": lambda r, v: (
        v.expr.morphology_gradient(ksize=r.choice([3, 5])),
        {},
    ),
    "normalize": lambda r, v: (
        v.expr.normalize(method=r.choice(["minmax", "zscore"])),
        {"dtype": "f32"},
    ),
    "pad_reflect": lambda r, v: (
        v.expr.pad(top=2, bottom=1, left=0, right=3, mode=r.choice(_BORDERS[:2])),
        {"h": v.h + 3, "w": v.w + 3},
    ),
    "pad_this": lambda r, v: (
        v.expr.pad(top=this.height // 4, left=2),
        {"h": v.h + v.h // 4, "w": v.w + 2},
    ),
    "rotate": lambda r, v: (
        v.expr.rotate(r.choice([180.0, 17.0, pl.col("angle")])),
        {},
    ),
    "block_reduce": lambda r, v: (
        (
            v.expr.block_reduce(height=2, width=2, reduction=r.choice(["mean", "max"])),
            {"h": v.h // 2, "w": v.w // 2},
        )
        if min(v.h, v.w) >= 8
        else None
    ),
    "channel_select": lambda r, v: (
        (v.expr.channel_select(r.choice([0, 2])), {"c": 1}) if v.c == 3 else None
    ),
    "rank_border": lambda r, v: (
        v.expr.rank_filter(
            height=3,
            width=5,
            q=r.choice([0.0, 50.0, 100.0]),
            border=r.choice(_BORDERS[:3]),
        ),
        {},
    ),
    "resize_filter": lambda r, v: (
        v.expr.resize(height=v.h, width=v.w, filter=r.choice(["nearest", "lanczos3"])),
        {},
    ),
    "blur_a_column": lambda r, v: (v.expr.blur(_PARAM), {}),
}


def _more(name: str) -> Step:
    def step(rng: random.Random, v: Value) -> "Value | None":
        made = MORE[name](rng, v)
        return None if made is None else replace(v, expr=made[0], **made[1])

    step.__name__ = name
    return step


#: The rest of the catalogue, thinly: each alone, and before a window.
MORE_STEPS: "list[tuple[Step, int]]" = [
    pair
    for name in MORE
    for pair in ((_more(name), 1), (_then_a_window(_more(name)), 1))
]

#: Each step, and how often it is drawn. Windows and filters are frequent:
#: they are what the pushdowns act on.
STEPS: "list[tuple[Step, int]]" = [
    (_crop, 8),
    (_crop_to_end, 2),
    (_crop_clip, 3),
    (_crop_this, 2),
    (_crop_row, 3),
    (_full_frame_crop, 2),
    (_zero_pad, 1),
    (_same_cast, 2),
    (_pad, 1),
    (_grayscale, 4),
    (_invert, 4),
    (_to_f32, 2),
    (_to_u8, 1),
    (_scale, 3),
    (_clamp, 2),
    (_threshold, 2),
    (_flip, 3),
    (_flip_some_rows, 1),
    (_transpose, 2),
    (_resize, 2),
    (_blur, 6),
    (_morphology, 4),
    (_median, 2),
    (_sobel, 2),
    (_then_a_window(_blur), 5),
    (_then_a_window(_median), 2),
    (_then_a_window(_grayscale, _morphology), 3),
    (_then_a_window(_blur, _invert, _blur), 2),
    (_then_a_window(_invert), 3),
    (_then_a_window(_to_f32, _scale, _blur, _clamp), 2),
    (_then_a_window(_grayscale, _sobel, _invert), 2),
    (_then_a_window(_many_blurs), 1),
    (_blur_this, 2),
    *MORE_STEPS,
]

BINARY = [
    "add",
    "subtract",
    "maximum",
    "minimum",
    "multiply",
    "blend",
    "divide",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
]


def _binary(rng: random.Random, values: "list[Value]") -> "Value | None":
    a = rng.choice(values)
    alike = [v for v in values if (v.h, v.w, v.c, v.dtype) == (a.h, a.w, a.c, a.dtype)]
    b = rng.choice(alike)
    names = [n for n in BINARY if not n.startswith("bitwise") or a.dtype == "u8"]
    name = rng.choice(names)
    # Either way round, so the same pair is sometimes written both ways.
    left, right = rng.choice([(a, b), (b, a)])
    return replace(a, expr=getattr(left.expr, name)(right.expr))


def _roots(rng: random.Random, policy: "dict[str, str]") -> "list[Value]":
    roots = []
    for column in rng.choice([["image"], ["image", "other"], ["image", "image"]]):
        declared = rng.random() < 0.7
        source = Pipeline().source(
            "image_bytes", **({"dtype": "u8"} if declared else {})
        )
        for setting, value in policy.items():
            source = getattr(source, setting)(value)
        roots.append(Value(pl.col(column).cv.pipe(source), H, W, 3, "u8"))
    return roots


def build(
    seed: int, policy: "dict[str, str] | None" = None
) -> "tuple[LazyPipelineExpr, dict[str, Sink], list[str]]":
    """The graph of ``seed``: the expression to sink, its sinks by output
    name, and the steps taken (for a failure's message). ``policy`` (one of
    :data:`POLICIES`) is set on every source and changes nothing else."""
    rng = random.Random(seed)
    values = _roots(rng, policy or {})
    steps, weights = zip(*STEPS, strict=True)
    trace: list[str] = []
    for _ in range(rng.randint(3, 12)):
        # Mostly extend the newest value (a chain), sometimes an older one
        # (a branch); now and then combine two.
        binary = rng.random() < 0.18
        step = rng.choices(steps, weights)[0]
        base = values[-1] if rng.random() < 0.6 else rng.choice(values)
        name = "binary" if binary else step.__name__.lstrip("_")
        try:
            made = _binary(rng, values) if binary else step(rng, base)
        except (ValueError, TypeError):
            # A step the plan refuses as it is built is not taken. (The
            # generator's own model of dtypes is rough: a filter may widen.)
            made = None
        if made is not None:
            values.append(made)
            trace.append(name)
    chosen = rng.sample(
        values[1:] or values, k=min(rng.randint(1, 4), len(values) - 1 or 1)
    )
    if values[-1] not in chosen:
        chosen[0] = values[-1]
    named = {f"o{i}": v for i, v in enumerate(chosen)}
    first, *rest = [v.expr.alias(name) for name, v in named.items()]
    expr = first.merge_pipe(*rest) if rest else first
    # `compact`: each row's exact elements, not the storage it is a view into.
    sinks = {name: Sink("tensor", {"compact": True}) for name in named}
    return expr, sinks, trace
