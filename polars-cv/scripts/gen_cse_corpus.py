#!/usr/bin/env python
"""(Re)record ``tests/golden/cse_corpus.json`` from the current build.

See ``tests/_cse_corpus.py`` for what is recorded and why. Recording is a
deliberate act: run this only when a change is *meant* to alter what a graph
shares, and say so in the commit — the fixture diff is the review.

Requires the compiled extension (``maturin develop``).

Usage::

    python scripts/gen_cse_corpus.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from tests._cse_corpus import CASES, record  # noqa: E402

FIXTURE = _PKG / "tests" / "golden" / "cse_corpus.json"


def main() -> int:
    # One case per line, so a fixture diff names exactly the cases that changed.
    lines = [
        f"  {json.dumps(case_id)}: {json.dumps(record(case_id), sort_keys=True)}"
        for case_id in sorted(CASES)
    ]
    FIXTURE.write_text(
        "{\n"
        f' "platform": {json.dumps(sys.platform)},\n'
        ' "cases": {\n' + ",\n".join(lines) + "\n }\n}\n"
    )
    print(f"wrote {FIXTURE.relative_to(_PKG)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
