"""A random graph returns the same arrays optimized and as written.

The differential guard over graphs nobody wrote by hand (see
``tests/_graph_fuzz.py`` for what a seed builds). Each graph runs with every
pass off, with every pass on, and with one random subset of the passes; the
outputs must be the same arrays, row for row, or the same refusal.

The fast lane runs a fixed handful of seeds on every push; the slow lane runs
a few thousand. A failure names its seed: ``build(seed)`` rebuilds the graph.
"""

from __future__ import annotations

import random
from collections import Counter

import polars as pl
import pytest

from polars_cv import OptFlags
from polars_cv._optimize import LOGICAL_PASS_NAMES, PASS_NAMES
from tests._graph_fuzz import POLICIES, build, frame
from tests._plan_view import graph_ops
from tests.conftest import plugin_required

FAST_SEEDS = range(60)
SLOW_SEEDS = range(60, 3060)


def _policies(seed: int) -> "list[dict[str, str]]":
    """The policies a seed's graph runs under on rough rows: one of
    :data:`POLICIES`, and where that one raises on a failing row (so only
    "it raised" can be compared), the same with failing rows kept, so which
    rows fail is compared too."""
    policy = POLICIES[seed % len(POLICIES)]
    if "on_error" in policy:
        return [policy]
    return [policy, {**policy, "on_error": "null_with_message"}]


def _run(
    seed: int, flags: OptFlags, policy: "dict[str, str] | None" = None
) -> "list | str":
    """The graph's outputs per row, or what refused it. ``policy``: on rows
    where steps fail and parameters are null, under this policy for such
    rows."""
    rough = policy is not None
    expr, sinks, _ = build(seed, policy)
    try:
        rows = frame(rough).lazy().select(o=expr.sink(sinks, opt_flags=flags))
        out = rows.collect()
    except (pl.exceptions.PolarsError, ValueError, TypeError) as error:
        # Not the message: batches run side by side, so which failing row is
        # the one reported is not fixed even for one graph.
        return f"refused: {type(error).__name__}"
    column = out["o"]
    if not isinstance(column.dtype, pl.Struct):
        return column.to_list()
    rows = column.struct.unnest().to_dicts()
    for row in rows:
        # Which rows failed, not the words: a window taken ahead of other
        # steps fails on the same rows but names the shape it met there.
        if "_error" in row:
            row["_error"] = row["_error"] is not None
    return rows


def _some_passes(seed: int) -> OptFlags:
    rng = random.Random(seed * 7919 + 1)
    return OptFlags(**{name: rng.random() < 0.5 for name in PASS_NAMES})


def _check(seed: int) -> str:
    """Compare one seed's graph across flag settings; how it went."""
    for policy in [*_policies(seed), None]:
        rough = policy is not None
        written = _run(seed, OptFlags.none(), policy)
        for label, flags in [("all", OptFlags.all()), ("some", _some_passes(seed))]:
            got = _run(seed, flags, policy)
            if got == written:
                continue
            _, _, trace = build(seed)
            kind = (
                "refusal"
                if isinstance(got, str) or isinstance(written, str)
                else "arrays"
            )
            pytest.fail(
                f"seed {seed}{f' on rough rows ({policy})' if rough else ''}: different "
                f"{kind} with {label} passes ({flags})\nsteps: {trace}\n"
                f"as written: {str(written)[:600]}\noptimized:  {str(got)[:600]}"
            )
    return "refused" if isinstance(written, str) else "ran"


@plugin_required
@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_a_random_graph_is_the_same_optimized_and_as_written(seed: int) -> None:
    _check(seed)


@plugin_required
def test_the_fast_seeds_exercise_every_logical_pass() -> None:
    """A generator whose graphs the passes leave alone would compare nothing."""
    # The generator writes one op per node, so a node pass has a run to act
    # on only once sharing has fused the chain: each is measured on top of it.
    cse = "common_subexpression_elimination"
    fired: Counter[str] = Counter()
    ran = 0

    def ops(expr: object, sinks: object, *on: str) -> list:
        flags = OptFlags(**{n: n in on for n in PASS_NAMES})
        return graph_ops(expr.graph(sinks, opt_flags=flags))  # type: ignore[attr-defined]

    for seed in FAST_SEEDS:
        expr, sinks, _ = build(seed)
        try:
            written, shared = ops(expr, sinks), ops(expr, sinks, cse)
        except (ValueError, TypeError):
            continue
        ran += 1
        fired[cse] += shared != written
        for name in LOGICAL_PASS_NAMES:
            if name != cse:
                fired[name] += ops(expr, sinks, cse, name) != shared
    assert ran >= len(FAST_SEEDS) * 0.8, f"only {ran} of the fast seeds plan"
    quiet = [name for name in LOGICAL_PASS_NAMES if fired[name] < 5]
    assert not quiet, (
        f"passes that changed fewer than 5 fast graphs: {quiet} ({dict(fired)})"
    )


@plugin_required
@pytest.mark.slow
def test_random_graphs_are_the_same_optimized_and_as_written() -> None:
    outcomes = Counter(_check(seed) for seed in SLOW_SEEDS)
    # Most graphs must run: a generator that mostly builds refusals compares
    # error names and little else.
    assert outcomes["ran"] >= len(SLOW_SEEDS) * 0.8, outcomes
