"""A masked form (``#[op(mask_of = ...)]``) is its base op's lazy method with
``mask=``, and ``gen_ops.masked_method`` refuses one whose fields have
drifted from the base op's: the one signature must be both ops'.

The guard's known-bad fixtures are the real ``reduce_masked`` entry with one
drift each; the known-good one is the entry as committed.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from polars_cv import Pipeline
from polars_cv.lazy import LazyPipelineExpr

_PKG = Path(__file__).resolve().parents[1]


def _gen_ops() -> Any:
    spec = importlib.util.spec_from_file_location(
        "gen_ops_masked_form", _PKG / "scripts" / "gen_ops.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _catalog() -> list[dict[str, Any]]:
    return json.loads((_PKG / "tests" / "golden" / "op_catalog.json").read_text())


def _masked() -> dict[str, Any]:
    masked = {op["name"]: op for op in _catalog() if op.get("mask_of")}
    assert set(masked) == {"reduce_masked", "normalize_percentile_masked"}
    return masked["reduce_masked"]


def _field(op: dict[str, Any], name: str) -> dict[str, Any]:
    return next(f for f in op["fields"] if f["name"] == name)


def test_the_committed_masked_form_renders_as_its_base_method() -> None:
    text = _gen_ops().masked_method(_masked(), _catalog())
    assert text.lstrip().startswith("def reduce(")
    assert "mask: LazyPipelineExpr | None = None" in text
    assert '_node_op("reduce_masked"' in text


_DRIFTS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    (
        "a default the base op lacks",
        lambda m: _field(m, "reduction").update(default="mean"),
    ),
    ("a renamed field", lambda m: _field(m, "axis").update(name="dim")),
    ("a retyped field", lambda m: _field(m, "axis").update(type={"kind": "node"})),
    (
        "a field the base op lacks",
        lambda m: m["fields"].append(_field(m, "axis") | {"name": "extra"}),
    ),
    ("a node not named mask", lambda m: _field(m, "mask").update(name="where")),
    ("a base that is not public", lambda m: m.update(mask_of="masked_select")),
    ("a base that does not exist", lambda m: m.update(mask_of="reduce_everything")),
]


@pytest.mark.parametrize("drift", [d for _, d in _DRIFTS], ids=[n for n, _ in _DRIFTS])
def test_a_drifted_masked_form_fails_generation(
    drift: Callable[[dict[str, Any]], None],
) -> None:
    masked = copy.deepcopy(_masked())
    drift(masked)
    with pytest.raises(ValueError, match="masked form|fields plus"):
        _gen_ops().masked_method(masked, _catalog())


def test_reduce_takes_a_mask_on_the_lazy_expression_only() -> None:
    lazy = inspect.signature(LazyPipelineExpr.reduce).parameters
    assert lazy["mask"].default is None
    assert lazy["mask"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "mask" not in inspect.signature(Pipeline.reduce).parameters
    assert not hasattr(LazyPipelineExpr, "reduce_masked")
