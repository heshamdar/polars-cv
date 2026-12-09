"""Every graph of the sharing corpus must cost and return what was recorded.

See ``tests/_cse_corpus.py`` for what is recorded and why, and
``scripts/gen_cse_corpus.py`` to re-record deliberately. More work than
recorded means sharing was lost; a different output means something was shared
that is not the same value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._cse_corpus import CASES, outputs, work
from tests.conftest import plugin_required
from tests.test_golden_corpus import _row_mismatch

FIXTURE = Path(__file__).resolve().parent / "golden" / "cse_corpus.json"


def _fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def test_the_fixture_covers_exactly_the_cases() -> None:
    """Both directions: no unrecorded case, no orphaned record."""
    recorded, defined = set(_fixture()["cases"]), set(CASES)
    assert not (defined - recorded), f"unrecorded: {sorted(defined - recorded)}"
    assert not (recorded - defined), f"orphaned: {sorted(recorded - defined)}"


def test_the_corpus_records_sharing() -> None:
    """A corpus whose graphs share nothing would pin nothing."""
    cases = _fixture()["cases"].values()
    saved = [c for c in cases if c["work"]["ops"] < c["as_written"]["ops"]]
    fewer_decodes = [
        c for c in cases if c["work"]["decodes"] < c["as_written"]["decodes"]
    ]
    assert len(saved) >= 8 and len(fewer_decodes) >= 10


#: Graphs written two ways that are one value, and near misses that are not:
#: named here so a re-recorded fixture cannot move one across silently.
WRITTEN_DIFFERENTLY = {
    "masks_combined_either_way": True,
    "an_integer_sum_either_way": True,
    "a_size_from_this_and_its_literal": True,
    "a_default_written_out": True,
    # Not proven equal bit for bit, so never merged.
    "a_float_sum_either_way": False,
    "a_sum_of_unknown_dtype_either_way": False,
    "a_difference_either_way": False,
}


@pytest.mark.parametrize("case_id", sorted(WRITTEN_DIFFERENTLY))
def test_work_written_differently_is_shared_only_where_proven(case_id: str) -> None:
    case = _fixture()["cases"][case_id]
    saved = case["as_written"]["ops"] - case["work"]["ops"]
    assert (saved > 0) == WRITTEN_DIFFERENTLY[case_id], case


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_the_case_runs_the_recorded_work(case_id: str) -> None:
    expr, fmt = CASES[case_id]()
    want = _fixture()["cases"][case_id]
    assert work(expr, fmt, True) == want["work"]
    assert work(expr, fmt, False) == want["as_written"]


@plugin_required
@pytest.mark.parametrize("opt_flags", [True, False], ids=["passes-on", "passes-off"])
@pytest.mark.parametrize("case_id", sorted(CASES))
def test_the_case_returns_the_recorded_outputs(case_id: str, opt_flags: bool) -> None:
    fixture = _fixture()
    expr, fmt = CASES[case_id]()
    got, want = outputs(expr, fmt, opt_flags), fixture["cases"][case_id]["outputs"]
    assert sorted(got) == sorted(want)
    same_platform = fixture["platform"] == sys.platform
    for name, rows in want.items():
        assert len(got[name]) == len(rows), name
        for i, (g, w) in enumerate(zip(got[name], rows)):
            why = _row_mismatch(g, w, same_platform)
            assert why is None, f"{name} row {i}: {why}"
