"""
Comparison of perceptual hashes: Hamming distance and percentage similarity.

Re-exported from :mod:`polars_cv`.
"""

from __future__ import annotations

import polars as pl

from .expressions import CvNamespace
from .lazy import LazyPipelineExpr
from .pipeline import Pipeline

#: A perceptual hash, as either function below takes it: a pipeline that ends
#: in ``perceptual_hash()``, or a stored hash (``sink()``, a ``list[u8]``, or
#: ``sink("array", ...)``) as an expression or a column name.
HashLike = LazyPipelineExpr | pl.Expr | str


def _hash_xor(hash1: HashLike, hash2: HashLike) -> LazyPipelineExpr:
    """The XOR of two hashes, in the plugin: a set bit is a differing one.

    A stored hash runs through ``source()``, which reads a ``list[u8]`` or
    ``Array[u8]`` column as the 1-D buffer ``perceptual_hash()`` produced, so
    pipelines and columns meet in the same op; hashes of different lengths are
    refused by the XOR's shape check.
    """

    def lift(h: HashLike) -> LazyPipelineExpr:
        if isinstance(h, LazyPipelineExpr):
            return h
        if isinstance(h, str):
            h = pl.col(h)
        if isinstance(h, pl.Expr):
            return CvNamespace(h).pipe(Pipeline().source())
        raise TypeError(
            f"a hash is a LazyPipelineExpr, a pl.Expr or a column name, got {type(h).__name__}"
        )

    return lift(hash1).bitwise_xor(lift(hash2))


def hamming_distance(hash1: HashLike, hash2: HashLike) -> LazyPipelineExpr:
    """
    Hamming distance between two perceptual hashes: the number of differing
    bits, one value per row.

    Either side may be a hash pipeline (``pl.col("img").cv.pipe(hash_pipe)``)
    or a stored hash: a ``list[u8]``/``Array[u8]`` column from
    ``sink()``/``sink("array")``, given as an expression or a name. So
    near-duplicate search over stored hashes is a cross join:

        >>> pairs = lf.join(lf, how="cross", suffix="_b").with_columns(
        ...     bits=hamming_distance("hash", "hash_b").sink()
        ... )

    Args:
        hash1: First hash.
        hash2: Second hash, the same length as the first.

    Returns:
        A scalar ``LazyPipelineExpr``; ``.sink()`` is a UInt32 column.
    """
    return _hash_xor(hash1, hash2).reduce_popcount().cast("u32")


def hash_similarity(hash1: HashLike, hash2: HashLike) -> LazyPipelineExpr:
    """
    Similarity percentage [0, 100] between two hashes, one value per row.

    Takes the same hashes as :func:`hamming_distance`. The share of bits that
    agree, out of the hashes' own length: a 256-bit hash is scored out of 256
    with nothing to say so. ``100 * (1 - differing / bits)``, computed in the
    pipeline.

    Args:
        hash1: First hash.
        hash2: Second hash, the same length as the first.

    Returns:
        A scalar ``LazyPipelineExpr``; ``.sink()`` is a Float64 column.
    """
    xor = _hash_xor(hash1, hash2)
    # The XOR is as long as either hash, so its byte count is the hash length,
    # never assumed.
    bits = xor.reduce("count").scale(8.0)
    agree = xor.reduce_popcount().divide(bits).neg().add_constant(1.0)
    return agree.scale(100.0)
