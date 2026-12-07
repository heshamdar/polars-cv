"""
Mask comparison and per-region statistics over pipeline expressions.

``mask_iou`` and ``mask_dice`` compare two binary masks; ``region_stats``
reduces per-pixel maps over contour regions. Re-exported from
:mod:`polars_cv`.
"""

from __future__ import annotations

import polars as pl

from .lazy import LazyPipelineExpr
from .pipeline import Pipeline


def mask_iou(
    pred: LazyPipelineExpr,
    target: LazyPipelineExpr,
    *,
    epsilon: float = 1e-7,
) -> LazyPipelineExpr:
    """
    Intersection over Union (IoU) of two binary masks, one value per row.

    ``sum(pred & target) / (sum(pred | target) + epsilon)``, computed in the
    pipeline: sink it (``.sink()``, a Float64 column) or merge it with other
    outputs.

    Args:
        pred: Mask expression (binary 0/255).
        target: Target mask expression.
        epsilon: Added to the union, so two empty masks score 0.

    Returns:
        A scalar ``LazyPipelineExpr``.
    """
    intersection = pred.bitwise_and(target).reduce("sum")
    union = pred.bitwise_or(target).reduce("sum")
    return intersection.divide(union.add_constant(epsilon))


def mask_dice(
    pred: LazyPipelineExpr,
    target: LazyPipelineExpr,
    *,
    epsilon: float = 1e-7,
) -> LazyPipelineExpr:
    """
    Dice coefficient of two binary masks, one value per row.

    ``2 * sum(pred & target) / (sum(pred) + sum(target) + epsilon)``,
    computed in the pipeline: sink it (``.sink()``, a Float64 column) or merge
    it with other outputs.

    Args:
        pred: Mask expression (binary 0/255).
        target: Target mask expression.
        epsilon: Added to the total, so two empty masks score 0.

    Returns:
        A scalar ``LazyPipelineExpr``.
    """
    intersection = pred.bitwise_and(target).reduce("sum")
    total = pred.reduce("sum").add(target.reduce("sum"))
    return intersection.scale(2.0).divide(total.add_constant(epsilon))


def region_stats(
    regions: pl.Expr,
    maps: "dict[str, tuple[LazyPipelineExpr, str]]",
    *,
    region_mode: str = "interior",
) -> LazyPipelineExpr:
    """
    Reduce several per-pixel maps over each contour region: regionprops for
    any map.

    Each entry is one ``label_reduce`` of its map over ``regions``, by a
    statistic named as ``statistics()`` names them (``"max"``, ``"median"``,
    ``"p90"``, ``"count"``, ...). The result is a struct of equal-length lists,
    one value per region in ``regions``' order; ``.unnest()`` then
    ``.explode(...)`` gives one row per region.

    Args:
        regions: A contour-set expression (``List[Contour]``), one set per row.
        maps: Output name -> ``(map, statistic)``; each map a single-channel
            ``LazyPipelineExpr`` aligned with ``regions``.
        region_mode: Which pixels a region holds: "interior" (default),
            "boundary" or "bbox", as ``label_reduce``.

    Returns:
        A merged ``LazyPipelineExpr``, one output per entry: ``.sink()``
        writes a ``Struct`` with one ``List(Float64)`` field per entry.

    Example:
        ```python
        >>> stats = polars_cv.region_stats(pl.col("regions"), {
        ...     "heat_max": (heat, "max"),
        ...     "heat_p90": (heat, "p90"),
        ...     "skin_min": (skin_distance, "min"),
        ... })
        >>> df.with_columns(stats=stats.sink()).unnest("stats").explode(
        ...     ["heat_max", "heat_p90", "skin_min"])
        ```
    """
    if not maps:
        raise ValueError("region_stats needs at least one (map, statistic) entry")
    nodes = []
    for name, (image, stat) in maps.items():
        step = Pipeline().label_reduce(regions, reduction=stat, region_mode=region_mode)
        nodes.append(image.pipe(step).alias(name))
    # Always a merge, so `.sink()` is a struct even for one entry.
    return nodes[0].merge_pipe(*nodes[1:])
