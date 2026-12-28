# Extension Types

polars-cv's values are Polars structs: a point is `{x, y}`, a contour is
`{exterior, holes, is_closed}`, a tensor is `{data, dtype, shape, strides,
offset}`. A struct says what fields it has, not what it *is*. Arrow
**extension types** add that: a column tagged `polars_cv.point` is a point by
type, and keeps that identity through Parquet and IPC. The `tensor` sink's
output is always tagged (`polars_cv.ndarray`); geometry outputs are plain
structs you can tag.

| Type | Class | Storage |
|------|-------|---------|
| `polars_cv.ndarray` | `NdArrayType` | `NUMPY_OUTPUT_SCHEMA` |
| `polars_cv.point` | `PointType` | `POINT_SCHEMA` |
| `polars_cv.contour` | `ContourType` | `CONTOUR_SCHEMA` |
| `polars_cv.bbox` | `BBoxType` | `BBOX_SCHEMA` |

The types are registered with Polars when you `import polars_cv`.

!!! warning
    Polars documents its extension-type API as unstable. polars-cv keeps its
    use of it in one module on each side, but behaviour may follow Polars
    changes between releases.

## Producing tagged columns

**Arrays** — `sink("tensor")` gives a `polars_cv.ndarray` column: the tensor
struct with the tag on it.

```python
import polars as pl
from polars_cv import NdArrayType, Pipeline, numpy_from_struct

pipe = Pipeline().source("image_bytes").resize(height=224, width=224)
out = lf.select(t=pl.col("image").cv.pipe(pipe).sink("tensor")).collect()

assert isinstance(out.schema["t"], NdArrayType)
arr = numpy_from_struct(out["t"][0])
```

**Geometry** — tag any column that already has the canonical storage with
`.ext.to(...)`. It is a zero-copy relabel, and Polars rejects it if the storage
does not match exactly.

```python
from polars_cv import POINT_SCHEMA, PointType

points = pl.DataFrame(
    {"p": [{"x": 1.0, "y": 2.0}]}, schema={"p": POINT_SCHEMA}
).select(pl.col("p").ext.to(PointType()))
```

Geometry functions return plain structs; tag their output the same way if you
want to keep the type.

## Consuming tagged columns

Every polars-cv expression accepts a tagged column wherever it accepts the
plain struct, and computes exactly the same result — every `.point`,
`.contour`, `.bbox` and `.cv` accessor, and pipeline sources such as
`source("contour")`. `numpy_from_struct` and `show_images` read
`sink("tensor")` output directly.

To check what a column is, test its dtype:

```python
isinstance(df.schema["p"], PointType)
```

This is a complete check. A column that carries the `polars_cv.point` name over
any other storage — say, written by another tool — comes back as Polars'
generic `pl.Extension`, never as `PointType`.

## Struct operations need `.ext.storage()`

Polars' struct operations do not see through a tag. On a tagged column these
fail:

| Operation | On a tagged column |
|-----------|-------------------|
| `.struct.field("x")` | error |
| `df.unnest(col)` | error |
| `.cast(<struct>)` | error |
| `pl.concat` with an untagged column | error |
| `.to_list()`, `.rows()`, indexing | work (plain dicts) |

Recover the struct first:

```python
df.select(pl.col("p").ext.storage().struct.field("x"))
```

This applies to every `sink("tensor")` column: read a field with
`pl.col("t").ext.storage().struct.field("shape")`. Reading rows needs
nothing: `numpy_from_struct(out["t"][0])` and `numpy_from_column(out["t"])`
take the tagged column as it is. (Before 0.42 there were three tensor sinks,
`numpy` and `torch` untagged and `ndarray` tagged; a plain struct written by
the first two is still read by `source("tensor")` and `numpy_from_struct`.)

## Persistence

A tagged column written to Parquet reads back tagged in any process that has
imported `polars_cv`. A process that has not reads it as Polars' generic
extension of the same name (`pl.Extension("polars_cv.point", ...)`, Polars 2.0's
default) — no data is lost, and `.ext.storage()` gives the plain struct. Setting
`POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage` reads the plain struct
directly instead.

Each row is written whole, `data` included. A row of `sink("tensor")` that is
a view (a crop, a flip) holds the storage it was cut from, so write
`sink("tensor", compact=True)` to persist only the elements each row reads.
