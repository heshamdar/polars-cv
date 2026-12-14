"""``publish.yml`` uploads no wheel that was not installed and tested.

``_wheel_gate.py`` states the rule and its limits; the fixtures below pin the
check on a known-good pair of workflows and on each way of breaking it.
"""

from __future__ import annotations

import pytest
import yaml

from tests import _wheel_gate as gate
from tests._discovery import workflow_files

pytestmark = pytest.mark.structural


def test_publish_uploads_only_tested_wheels() -> None:
    workflows = {wf.name: yaml.safe_load(wf.read_text()) for wf in workflow_files()}
    assert gate.problems(workflows) == []


def test_ci_and_publish_test_wheels_through_one_workflow() -> None:
    """``ci.yml`` runs the workflow a release runs, so a wheel that stopped
    passing is found on main rather than at the release."""
    called = {
        wf.name: {
            file
            for job in yaml.safe_load(wf.read_text())["jobs"].values()
            if (file := gate._called(job)) is not None
        }
        for wf in workflow_files()
    }
    assert called[gate.PUBLISH], "publish.yml calls no workflow: the scan drifted"
    assert called[gate.PUBLISH] <= called["ci.yml"]


# ---------------------------------------------------------------------------
# Fixtures: the check rejects what it claims to and accepts the sound form
# ---------------------------------------------------------------------------

_PUBLISH = """
jobs:
  wheels:
    uses: ./.github/workflows/wheels.yml
  sdist:
    runs-on: ubuntu-latest
    steps:
      - run: maturin sdist
  publish:
    needs: [wheels, sdist]
    if: github.event_name == 'release'
    steps:
      - uses: pypa/gh-action-pypi-publish@release/v1
"""

_WHEELS = """
jobs:
  plan:
    runs-on: ubuntu-latest
    steps:
      - run: echo targets
  build:
    needs: [plan]
    runs-on: ${{ matrix.wheel.os }}
    strategy:
      matrix:
        wheel: ${{ fromJSON(needs.plan.outputs.targets) }}
    steps:
      - uses: PyO3/maturin-action@v1
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-${{ matrix.wheel.target }}
  test:
    needs: [plan, build]
    runs-on: ${{ matrix.wheel.os }}
    strategy:
      matrix:
        wheel: ${{ fromJSON(needs.plan.outputs.targets) }}
        python: [lowest, highest]
    steps:
      - uses: actions/download-artifact@v8
        with:
          name: wheels-${{ matrix.wheel.target }}
      - run: |
          uv sync --group dev --no-install-project
          uv pip install ../dist/*.whl
      - env:
          POLARS_CV_REQUIRE_PLUGIN: "1"
          POLARS_CV_TEST_INSTALLED: "1"
        run: python -m pytest tests/
"""


def _problems(publish: str = _PUBLISH, wheels: str = _WHEELS) -> list[str]:
    return gate.problems(
        {"publish.yml": yaml.safe_load(publish), "wheels.yml": yaml.safe_load(wheels)}
    )


def _edited(text: str, old: str, new: str) -> str:
    assert old in text, f"the fixture no longer contains {old!r}"
    return text.replace(old, new)


def test_the_sound_workflows_are_accepted() -> None:
    assert _problems() == []


def test_literal_matrices_that_agree_are_accepted() -> None:
    expr = "${{ fromJSON(needs.plan.outputs.targets) }}"
    assert _problems(wheels=_WHEELS.replace(expr, "[{os: a}, {os: b}]")) == []


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("needs: [wheels, sdist]", "needs: [sdist]", "uploads without needing"),
        (
            "if: github.event_name == 'release'",
            "if: always() && github.event_name == 'release'",
            "run after a job it needs failed",
        ),
        (
            "if: github.event_name == 'release'",
            "if: ${{ !cancelled() }}",
            "run after a job it needs failed",
        ),
        (
            "    uses: ./.github/workflows/wheels.yml",
            "    steps:\n      - uses: PyO3/maturin-action@v1",
            "builds wheels itself",
        ),
    ],
)
def test_a_publish_job_that_can_skip_the_tests_is_rejected(
    old: str, new: str, reason: str
) -> None:
    found = _problems(publish=_edited(_PUBLISH, old, new))
    assert any(reason in p for p in found), found


_TEST_MATRIX = (
    "        wheel: ${{ fromJSON(needs.plan.outputs.targets) }}\n"
    "        python: [lowest, highest]"
)
_PYTEST_ENV = (
    '          POLARS_CV_REQUIRE_PLUGIN: "1"\n          POLARS_CV_TEST_INSTALLED: "1"'
)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # The test job gone: its steps no longer run pytest.
        ("run: python -m pytest tests/", "run: echo ok", "no job tests the wheels"),
        ("needs: [plan, build]", "needs: [plan]", "does not need `build`"),
        # A second copy of the targets, one short.
        (_TEST_MATRIX, "        wheel: [{os: a}]", "matrix is not `build`'s"),
        (
            _TEST_MATRIX,
            _TEST_MATRIX + "\n        exclude:\n          - python: lowest",
            "excludes legs",
        ),
        (
            "    needs: [plan, build]\n    runs-on: ${{ matrix.wheel.os }}",
            "    needs: [plan, build]\n    runs-on: ubuntu-latest",
            "runner that built the wheel",
        ),
        (
            "      - uses: actions/download-artifact@v8\n        with:\n"
            "          name: wheels-${{ matrix.wheel.target }}",
            "      - uses: actions/download-artifact@v8\n        with:\n"
            "          name: wheels-x86_64",
            "does not download the artifact",
        ),
        (
            "    needs: [plan, build]",
            "    needs: [plan, build]\n    if: github.event_name == 'release'",
            "skipped or allowed to fail",
        ),
        (
            "    needs: [plan, build]",
            "    needs: [plan, build]\n    continue-on-error: true",
            "skipped or allowed to fail",
        ),
        (
            "      - env:\n" + _PYTEST_ENV,
            "      - continue-on-error: true\n        env:\n" + _PYTEST_ENV,
            "a step that is allowed to fail",
        ),
        (
            "      - env:\n" + _PYTEST_ENV,
            "      - if: runner.os == 'Linux'\n        env:\n" + _PYTEST_ENV,
            "only conditionally",
        ),
        (
            "      - run: |\n          uv sync",
            "      - if: runner.os == 'Linux'\n        run: |\n          uv sync",
            "never installs",
        ),
        # Tested from source: the artifact is downloaded and never installed.
        ("uv pip install ../dist/*.whl", "maturin develop", "compiles the extension"),
        ("uv pip install ../dist/*.whl", "uv pip install .", "never installs"),
        (
            '          POLARS_CV_REQUIRE_PLUGIN: "1"\n',
            "",
            "without POLARS_CV_REQUIRE_PLUGIN=1",
        ),
        (
            'POLARS_CV_TEST_INSTALLED: "1"',
            'POLARS_CV_TEST_INSTALLED: "0"',
            "without POLARS_CV_TEST_INSTALLED=1",
        ),
    ],
)
def test_a_wheel_test_that_is_not_a_gate_is_rejected(
    old: str, new: str, reason: str
) -> None:
    found = _problems(wheels=_edited(_WHEELS, old, new))
    assert any(reason in p for p in found), found


def test_a_publish_workflow_with_no_upload_is_a_broken_scan() -> None:
    publish = _edited(_PUBLISH, "pypa/gh-action-pypi-publish@release/v1", "x/y@v1")
    assert any("found no job that uploads" in p for p in _problems(publish=publish))
