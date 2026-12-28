"""How lazy expressions become a graph: aliases, ``merge_pipe``, and which
nodes reach the wire.

An alias names an output, so an alias names exactly one node (two nodes under
one alias are refused), and a node may carry several (each an output).
``merge_pipe`` is never a node of its own: its outputs are its branches',
each under its alias, so a bare ``sink()`` (or one format) writes every
branch and an unaliased branch is refused. Only nodes an output needs are
serialized.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import LazyPipelineExpr, Pipeline, Sink, numpy_from_struct
from tests.conftest import plugin_required


def _img(column: str = "image") -> LazyPipelineExpr:
    return pl.col(column).cv.pipe(Pipeline().source("image_bytes", dtype="u8"))


def _wire_nodes(expr: LazyPipelineExpr, fmt, **kwargs) -> dict:
    return expr.graph(fmt, **kwargs)._to_dict()["nodes"]


class TestAliases:
    def test_one_alias_on_two_nodes_is_refused(self) -> None:
        img = _img()
        a = img.pipe(Pipeline().grayscale()).alias("x")
        b = img.pipe(Pipeline().blur(2.0)).alias("x")
        with pytest.raises(ValueError, match="'x'.*two different nodes"):
            a.merge_pipe(b).sink({"x": "tensor"})

    def test_a_node_may_carry_several_aliases(self) -> None:
        gray = _img().pipe(Pipeline().grayscale())
        graph = (
            gray.alias("p")
            .merge_pipe(gray.alias("q"))
            .graph({"p": "tensor", "q": "png"})
        )
        outputs = graph._to_dict()["outputs"]
        assert set(outputs) == {"p", "q"}
        assert outputs["p"]["node"] == outputs["q"]["node"]

    def test_the_same_alias_on_the_same_node_twice_is_one_output(self) -> None:
        gray = _img().pipe(Pipeline().grayscale()).alias("g")
        graph = gray.merge_pipe(gray).graph({"g": "tensor"})
        assert set(graph._to_dict()["outputs"]) == {"g"}


class TestMergePipe:
    def test_the_merge_node_is_not_serialized(self) -> None:
        img = _img()
        a = img.pipe(Pipeline().grayscale()).alias("a")
        b = img.pipe(Pipeline().blur(1.0)).alias("b")
        merged = a.merge_pipe(b)
        for opt in (True, False):
            nodes = _wire_nodes(merged, {"a": "tensor", "b": "tensor"}, opt_flags=opt)
            # The source, `a` and `b`: nothing reads the merge node.
            assert len(nodes) == 3, (opt, nodes)

    def test_a_nested_merge_reaches_every_branch(self) -> None:
        img = _img()
        a = img.pipe(Pipeline().grayscale()).alias("a")
        b = img.pipe(Pipeline().blur(1.0)).alias("b")
        c = img.pipe(Pipeline().flip_h()).alias("c")
        graph = (
            a.merge_pipe(b)
            .merge_pipe(c)
            .graph({"a": "tensor", "b": "tensor", "c": "tensor"})
        )
        assert set(graph._to_dict()["outputs"]) == {"a", "b", "c"}


@plugin_required
class TestAMergedNodesOutputsAreItsBranches:
    """``sink()``/``graph()``/``explain()`` without a dict, on a merged node,
    write every branch: it has no output of its own to write instead."""

    @staticmethod
    def _branches() -> tuple[LazyPipelineExpr, LazyPipelineExpr]:
        img = _img()
        gray = img.pipe(Pipeline().grayscale())
        return (
            img.pipe(Pipeline().perceptual_hash()).alias("hash"),
            gray.pipe(Pipeline().reduce("mean")).alias("brightness"),
        )

    @staticmethod
    def _outputs(expr: LazyPipelineExpr, fmt=None) -> dict:
        return expr.graph(fmt)._to_dict()["outputs"]

    def test_no_format_is_every_branch_as_its_own_type(self) -> None:
        hash_, brightness = self._branches()
        merged = hash_.merge_pipe(brightness)
        assert self._outputs(merged) == self._outputs(
            merged, {"hash": None, "brightness": None}
        )

    def test_one_format_is_every_branchs(self) -> None:
        img = _img()
        a = img.pipe(Pipeline().grayscale()).alias("a")
        b = img.pipe(Pipeline().blur(1.0)).alias("b")
        merged = a.merge_pipe(b)
        for fmt in ("png", Sink.jpeg(quality=70)):
            assert self._outputs(merged, fmt) == self._outputs(
                merged, {"a": fmt, "b": fmt}
            )

    def test_a_merged_branch_gives_its_own_branches(self) -> None:
        hash_, brightness = self._branches()
        sharp = _img().pipe(Pipeline().grayscale().reduce("std")).alias("sharp")
        nested = hash_.merge_pipe(brightness).merge_pipe(sharp)
        assert set(self._outputs(nested)) == {"hash", "brightness", "sharp"}

    def test_the_merged_nodes_own_alias_names_no_output(self) -> None:
        hash_, brightness = self._branches()
        merged = hash_.merge_pipe(brightness).alias("features")
        assert set(self._outputs(merged)) == {"hash", "brightness"}

    @pytest.mark.parametrize("first", [True, False])
    def test_an_unaliased_branch_is_refused(self, first: bool) -> None:
        hash_, brightness = self._branches()
        bare = _img().pipe(Pipeline().grayscale().reduce("max"))
        merged = bare.merge_pipe(hash_) if first else hash_.merge_pipe(brightness, bare)
        where = "branch 1 of 2" if first else "branch 3 of 3"
        for call in (merged.sink, merged.graph, merged.explain):
            with pytest.raises(ValueError, match=f"{where} .*has no alias"):
                call()
            with pytest.raises(ValueError, match=f"{where} .*has no alias"):
                call("list")

    def test_a_dict_still_picks_outputs_past_an_unaliased_branch(self) -> None:
        hash_, _ = self._branches()
        bare = _img().pipe(Pipeline().grayscale().reduce("max"))
        assert set(self._outputs(hash_.merge_pipe(bare), {"hash": None})) == {"hash"}

    def test_explain_agrees_with_the_dict_form(self) -> None:
        hash_, brightness = self._branches()
        merged = hash_.merge_pipe(brightness)
        assert merged.explain() == merged.explain({"hash": None, "brightness": None})

    def test_a_node_reading_a_merged_node_has_its_own_output(self) -> None:
        a = _img().pipe(Pipeline().grayscale()).alias("a")
        b = _img().pipe(Pipeline().blur(1.0)).alias("b")
        flipped = a.merge_pipe(b).pipe(Pipeline().flip_h())
        assert set(self._outputs(flipped, "tensor")) == {"_output"}


class TestMergePipeExecutes:
    @pytest.fixture
    def df(self, create_test_png: Callable[..., bytes]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "image": [create_test_png(8, 6, (40, 80, 120))],
                "other": [create_test_png(4, 4, (200, 10, 10))],
            }
        )

    @staticmethod
    def _run(df: pl.DataFrame, expr: pl.Expr) -> object:
        return df.lazy().select(o=expr).collect().item()

    def test_a_bare_sink_is_a_struct_of_every_branch(self, df: pl.DataFrame) -> None:
        img = _img()
        gray = img.pipe(Pipeline().grayscale())
        hash_ = img.pipe(Pipeline().perceptual_hash()).alias("hash")
        brightness = gray.pipe(Pipeline().reduce("mean")).alias("brightness")
        sharpness = gray.pipe(Pipeline().laplacian().reduce("std")).alias("sharpness")
        merged = hash_.merge_pipe(brightness, sharpness)
        bare = df.lazy().select(o=merged.sink()).collect()["o"]
        named = (
            df.lazy()
            .select(
                o=merged.sink({"hash": None, "brightness": None, "sharpness": None})
            )
            .collect()["o"]
        )
        assert bare.dtype == named.dtype
        assert set(bare.struct.fields) == {"hash", "brightness", "sharpness"}
        assert bare.to_list() == named.to_list()

    def test_one_format_writes_every_branch(self, df: pl.DataFrame) -> None:
        gray = _img().pipe(Pipeline().grayscale()).alias("gray")
        brighter = gray.pipe(Pipeline().add_constant(50)).alias("brighter")
        out = self._run(df, brighter.merge_pipe(gray).sink("tensor"))
        np.testing.assert_array_equal(
            numpy_from_struct(out["gray"]),
            numpy_from_struct(self._run(df, gray.sink("tensor"))),
        )
        np.testing.assert_array_equal(
            numpy_from_struct(out["brighter"]),
            numpy_from_struct(self._run(df, brighter.sink("tensor"))),
        )

    def test_branches_from_different_columns(self, df: pl.DataFrame) -> None:
        a = _img().pipe(Pipeline().grayscale()).alias("a")
        b = _img("other").pipe(Pipeline().grayscale()).alias("b")
        out = self._run(df, a.merge_pipe(b).sink({"a": "tensor", "b": "tensor"}))
        assert numpy_from_struct(out["a"]).shape == (6, 8, 1)
        assert numpy_from_struct(out["b"]).shape == (4, 4, 1)

    def test_merging_an_upstream_node(self, df: pl.DataFrame) -> None:
        img = _img().alias("img")
        gray = img.pipe(Pipeline().grayscale()).alias("gray")
        out = self._run(
            df, gray.merge_pipe(img).sink({"img": "tensor", "gray": "tensor"})
        )
        assert numpy_from_struct(out["img"]).shape == (6, 8, 3)
        assert numpy_from_struct(out["gray"]).shape == (6, 8, 1)


class TestOnlyNeededNodesAreSerialized:
    def test_a_node_no_output_reads_is_dropped(self) -> None:
        img = _img()
        used = img.pipe(Pipeline().grayscale()).alias("used")
        unused = img.pipe(Pipeline().blur(3.0)).alias("unused")
        for opt in (True, False):
            nodes = _wire_nodes(
                used.merge_pipe(unused), {"used": "tensor"}, opt_flags=opt
            )
            ops = [op["op"] for n in nodes.values() for op in n["ops"]]
            assert "blur" not in ops, (opt, nodes)
