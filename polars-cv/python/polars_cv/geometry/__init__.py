"""
Geometry for polars-cv: the point, contour and bounding-box schemas and the
`.point`/`.contour`/`.bbox` expression namespaces.

This module provides geometric entity schemas (points, contours, bounding boxes)
and operations for working with them in Polars DataFrames.

Key schemas:
- `POINT_SCHEMA`: Single 2D point with x, y coordinates
- `CONTOUR_SCHEMA`: Contour with exterior ring and optional holes
- `BBOX_SCHEMA`: Axis-aligned bounding box

Key namespaces:
- `.contour`: Operations on contour columns (area, perimeter, winding, etc.)
- `.point`: Operations on point columns (normalize, translate, scale, etc.)

Example:
```python
    >>> import polars as pl
    >>> from polars_cv.geometry import CONTOUR_SCHEMA
    >>>
    >>> # Create contour data
    >>> lf = pl.LazyFrame({
    ...     "contour": [
    ...         {"exterior": [{"x": 0, "y": 0}, {"x": 100, "y": 0},
    ...                       {"x": 100, "y": 100}, {"x": 0, "y": 100}],
    ...          "holes": [],
    ...          "is_closed": True}
    ...     ]
    ... }).cast({"contour": CONTOUR_SCHEMA})
    >>>
    >>> # Compute area
    >>> lf.with_columns(area=pl.col("contour").contour.area()).collect()
```
"""

from .bbox import BBoxNamespace  # noqa: F401 — namespace auto-registers
from .coords import (
    BoxFormat,
    bbox_from_coords,
    contour_from_coords,
    contour_set_from_coords,
    point_from_coords,
)
from .schemas import (
    ANNOTATED_POINT_SCHEMA,
    BBOX_SCHEMA,
    CONTOUR_SCHEMA,
    CONTOUR_SET_SCHEMA,
    CORRESPONDENCE_SCHEMA,
    POINT_SCHEMA,
    POINT_SET_SCHEMA,
    RING_SCHEMA,
)

__all__ = [
    # Schemas
    "POINT_SCHEMA",
    "ANNOTATED_POINT_SCHEMA",
    "POINT_SET_SCHEMA",
    "RING_SCHEMA",
    "CONTOUR_SCHEMA",
    "CONTOUR_SET_SCHEMA",
    "CORRESPONDENCE_SCHEMA",
    "BBOX_SCHEMA",
    # Constructors from coordinate lists
    "point_from_coords",
    "bbox_from_coords",
    "BoxFormat",
    "contour_from_coords",
    "contour_set_from_coords",
]
