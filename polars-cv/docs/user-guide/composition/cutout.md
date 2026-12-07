# Worked example: a cutout

Pipelines compose into a graph: branches read one decode, binary ops bring
them back together, and the optimiser runs each distinct value once. This
example cuts a cup and saucer out of a photo with a transparent background:
two cues find the china (bright pixels, and the saturated red that the brown
table lacks), their union is traced to an outline, and the outline is
rasterized back into an alpha channel for the photo.

![A photo of an espresso cup on a saucer on a wooden table, and the same photo with the table made transparent.](../../assets/readme-cutout.png)

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline

base = Pipeline().source("file_path", allowed_roots=["photos"]).resize_max(512)
img = pl.col("path").cv

# Two cues, each written as if it stood alone. The threshold is a column.
bright = img.pipe(base.grayscale().threshold(190))
saturated = img.pipe(
    base.to_hsv().channel_select(1).threshold(pl.col("min_saturation"))
)

# Rejoin: either cue, cleaned up and traced; keep the largest outline's hull.
outline = bright.maximum(saturated).pipe(
    Pipeline().morphology_open(ksize=5).extract_contours().largest().convex_hull()
)

# The outline as an anti-aliased alpha channel joined to the photo's colours.
photo = img.pipe(base)
alpha = outline.rasterize(shape=photo, supersample=4)
cutout = photo.channel_merge(alpha).alias("cutout")

expr = cutout.merge_pipe(outline.area().alias("area"))
paths = sorted(str(p) for p in Path("photos").glob("*.jpg"))
out = (
    pl.LazyFrame({"path": paths, "min_saturation": 210})
    .with_columns(o=expr.sink({"cutout": "png", "area": None}))
    .unnest("o")
    .collect()
)
```

## The graph that runs

`expr.explain({"cutout": "png", "area": None})` prints the graph that runs,
with each op's planned dtype and shape; `expr.show_graph(...)` draws it (that
needs `polars-cv[viz]` and Graphviz's `dot`):

![The optimised graph: one source node reads and resizes the image; one branch converts it to HSV and thresholds the saturation; a second node thresholds the brightness, takes the maximum with the saturation branch, cleans it up and traces the outline's hull; the hull feeds an area node and a rasterize node, whose alpha the photo's channels are merged with into the cutout.](../../assets/readme-cutout-graph.svg)

Written out, this is eight nodes with three decodes; it runs as six with one.
The optimiser computes each distinct value once: the three pipelines built
from `base` share one read and resize (node `n0`), and each linear run of
steps that nothing else reads becomes a single node, so the brightness
threshold runs straight through `maximum` to the hull in one (`|` marks the
ops that run fused). `explain(..., optimized=False)` shows the graph as
written; the outputs are byte for byte the same.

The whole graph is one Polars expression: it runs in the lazy and streaming
engines, per row, with `min_saturation` read from each row's column, and
returns the PNG and the outline's area together.

`scripts/make_readme_cutout.py` generates both figures from scikit-image's
`coffee.png` (CC0).
