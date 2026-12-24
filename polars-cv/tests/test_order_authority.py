"""One mapping from an element to an integer that orders as it does:
``view-buffer/src/core/order.rs``, ``Ranked``.

Percentiles, histograms, lookup tables and the rank filter all select, count
or index by it. The rank filter came with a trait of its own for the same ten
dtypes, down to the float formula, on the branch that added this one, and
nothing refused it.

This is a source scan (two traits with the same methods are no compile error).
Its limits: it sees a mapping with an inverse called ``of_key``, and the
formula that orders a float's bits; one written otherwise is not seen.
The fixtures below pin what it must and must not report.
"""

from __future__ import annotations

import re

import pytest

from tests._discovery import REPO_ROOT as ROOT
from tests._discovery import requires_checkout, rust_sources

pytestmark = pytest.mark.structural

AUTHORITY = ROOT / "view-buffer/src/core/order.rs"

SECOND_MAPPING = re.compile(
    r"\bfn\s+of_key\b"
    # `bits ^ ((bits >> 31) as u32 >> 1)`: all but the sign flipped under it.
    r"|>>\s*(?:31|63|\(<[^>]+>::BITS - 1\))\s*\)+\s*as\s+\$?\w+\s*>>\s*1\b"
)


def mappings(source: str) -> list[str]:
    """Lines of Rust *source* that map elements to ranks, outside comments."""
    code = [(line, line.split("//", 1)[0]) for line in source.splitlines()]
    return [line.strip() for line, text in code if SECOND_MAPPING.search(text)]


@pytest.mark.parametrize(
    "snippet",
    [
        "fn of_key(key: Self::Key) -> Self;",
        "bits ^ ((bits >> 31) as u32 >> 1) as i32",
        "bits ^ ((bits >> 63) as u64 >> 1) as i64",
        "bits ^ ((bits >> (<$key>::BITS - 1)) as $bits >> 1) as $key",
    ],
)
def test_a_second_mapping_is_reported(snippet: str) -> None:
    assert mappings(snippet) == [snippet]


@pytest.mark.parametrize(
    "snippet",
    [
        "let low = T::of_key(low);",
        "pub(crate) fn of_rank(rank: Option<usize>) -> Self {",
        "assert_eq!(value ^ (value >> 15), magnitude as i16);",
        "// bits ^ ((bits >> 31) as u32 >> 1)",
    ],
)
def test_a_use_of_it_is_not_reported(snippet: str) -> None:
    assert mappings(snippet) == []


@requires_checkout
def test_only_the_authority_maps_an_element_to_its_place() -> None:
    sources = [
        p
        for p in rust_sources()
        if p != AUTHORITY
        and p.relative_to(ROOT)
        .as_posix()
        .startswith(("view-buffer/src", "polars-cv/src"))
    ]
    assert len(sources) > 50, "the scan found too few Rust files to mean anything"
    found = {
        p.relative_to(ROOT).as_posix(): hits
        for p in sources
        if (hits := mappings(p.read_text()))
    }
    assert not found, f"read `core::order::Ranked` instead: {found}"
    assert mappings(AUTHORITY.read_text()), "the declaration itself was not seen"
