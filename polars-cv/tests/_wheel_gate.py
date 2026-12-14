"""The release gate: no wheel reaches PyPI without having been tested.

``publish.yml`` uploads what ``wheels.yml`` builds. The wheels are release
(fat LTO) builds for five platforms, and no other lane runs one: every test
job elsewhere builds debug with ``maturin develop``. So the publish workflow
tests each wheel as an installed artifact first, and :func:`problems` holds
the three things that make that a gate rather than a job that happens to run:

- the job that uploads ``needs`` the wheels job, and no ``if:`` lets it run
  after a failure;
- the test job's matrix is the build job's, on the same runners, with no
  leg excluded, skipped or allowed to fail, and it downloads the artifact the
  build job uploaded;
- the test job installs that wheel and compiles nothing, and its pytest step
  sets ``POLARS_CV_REQUIRE_PLUGIN`` and ``POLARS_CV_TEST_INSTALLED``, so the
  suite neither skips without the extension nor imports the checkout's copy.

A scan of hand-written workflow YAML (the weakest guard kind: neither the
compiler nor a runtime check can see CI config), parsed rather than searched
as text. Limits: it reads the structure, not the shell. A test job that
installs the wheel and then tests something else, a matrix expression that
evaluates to fewer targets than it names, or a wheel uploaded by a step this
does not recognise as a build would pass. ``test_wheel_gate.py`` holds it to
known-bad and known-good workflows.
"""

from __future__ import annotations

import re
from typing import Any

PUBLISH = "publish.yml"

#: A step that uploads to a package index.
_UPLOAD_ACTION = "pypa/gh-action-pypi-publish"
#: A step that builds a wheel.
_BUILD_ACTION = "PyO3/maturin-action"
#: Status functions that let a job run although one it needs did not succeed.
_RUNS_AFTER_FAILURE = re.compile(r"\b(always|failure|cancelled)\s*\(")
#: Anything in a test job that compiles the extension instead of installing it.
_COMPILES = re.compile(r"\b(maturin|cargo)\b")
#: What the pytest step's environment must hold.
_REQUIRED_ENV = {"POLARS_CV_REQUIRE_PLUGIN": "1", "POLARS_CV_TEST_INSTALLED": "1"}

Workflow = dict[str, Any]


def _steps(job: Workflow) -> list[Workflow]:
    return job.get("steps") or []


def _uses(job: Workflow, action: str) -> list[Workflow]:
    return [s for s in _steps(job) if str(s.get("uses", "")).startswith(action + "@")]


def _needs(job: Workflow) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def _needed(jobs: dict[str, Workflow], name: str) -> set[str]:
    """Every job ``name`` cannot run without, directly or through another."""
    seen: set[str] = set()
    todo = _needs(jobs[name])
    while todo:
        current = todo.pop()
        if current in seen or current not in jobs:
            continue
        seen.add(current)
        todo += _needs(jobs[current])
    return seen


def _called(job: Workflow) -> str | None:
    """The file name of the local workflow ``job`` calls, if it calls one."""
    match = re.fullmatch(r"\./\.github/workflows/([^/@]+)", str(job.get("uses", "")))
    return match[1] if match else None


def _matrix(job: Workflow) -> dict[str, Any]:
    return (job.get("strategy") or {}).get("matrix") or {}


def _artifact(job: Workflow, action: str) -> set[str]:
    return {str((s.get("with") or {}).get("name")) for s in _uses(job, action)}


def _test_leg_problems(name: str, test: Workflow, build_name: str, build: Workflow):
    """Why ``test`` does not test every wheel ``build`` makes, as installed."""
    where = f"job `{name}`"
    if build_name not in _needs(test):
        yield f"{where} does not need `{build_name}`"
    matrix, built = _matrix(test), _matrix(build)
    drifted = sorted(k for k in built if matrix.get(k) != built[k])
    if drifted or not built:
        yield (
            f"{where}'s matrix is not `{build_name}`'s (differs in "
            f"{drifted or 'everything: there is no build matrix'}): a wheel "
            "could be built and not tested"
        )
    if "exclude" in matrix:
        yield f"{where}'s matrix excludes legs"
    if test.get("runs-on") != build.get("runs-on"):
        yield f"{where} does not run on the runner that built the wheel"
    uploaded = _artifact(build, "actions/upload-artifact")
    if not uploaded or _artifact(test, "actions/download-artifact") != uploaded:
        yield f"{where} does not download the artifact `{build_name}` uploads"
    if "if" in test or "continue-on-error" in test:
        yield f"{where} can be skipped or allowed to fail"

    steps = _steps(test)
    if any("continue-on-error" in s for s in steps):
        yield f"{where} has a step that is allowed to fail"
    runs = [(s, str(s.get("run", ""))) for s in steps]
    if _uses(test, _BUILD_ACTION) or any(_COMPILES.search(run) for _, run in runs):
        yield f"{where} compiles the extension instead of installing the wheel"
    # An extra, conditional install (the manylinux-floor container) is fine;
    # the one the suite runs against must not be.
    if not any(
        re.search(r"pip install\b.*\.whl", run) and "if" not in s for s, run in runs
    ):
        yield f"{where} never installs a built wheel on every leg (`pip install ….whl`)"
    tests = [s for s, run in runs if "pytest" in run]
    if any("if" in s for s in tests):
        yield f"{where} runs the suite only conditionally"
    for step in tests:
        env = {**(test.get("env") or {}), **(step.get("env") or {})}
        for key, value in _REQUIRED_ENV.items():
            if str(env.get(key)) != value:
                yield f"{where} runs pytest without {key}={value}"


def _wheel_workflow_problems(file: str, workflow: Workflow) -> list[str]:
    """Why the called workflow ``file`` does not test each wheel it builds."""
    jobs: dict[str, Workflow] = workflow.get("jobs") or {}
    builds = {n: j for n, j in jobs.items() if _uses(j, _BUILD_ACTION)}
    tests = {
        n: j
        for n, j in jobs.items()
        if n not in builds and any("pytest" in str(s.get("run", "")) for s in _steps(j))
    }
    problems = []
    for build_name, build in builds.items():
        if not tests:
            problems.append(f"{file}: no job tests the wheels `{build_name}` builds")
        candidates = [
            list(_test_leg_problems(name, test, build_name, build))
            for name, test in tests.items()
        ]
        # One sound test job per build job is enough; report the closest miss.
        if candidates and all(candidates):
            problems += [f"{file}: {p}" for p in min(candidates, key=len)]
    return problems


def problems(workflows: dict[str, Workflow]) -> list[str]:
    """Why a wheel could be uploaded untested; empty when the gate holds.

    Args:
        workflows: Each workflow file's parsed YAML by file name: the
            publish workflow and every local workflow it calls.
    """
    jobs: dict[str, Workflow] = workflows[PUBLISH].get("jobs") or {}
    uploaders = [name for name, job in jobs.items() if _uses(job, _UPLOAD_ACTION)]
    if not uploaders:
        return [f"{PUBLISH}: found no job that uploads (`{_UPLOAD_ACTION}`)"]

    found: list[str] = []
    for name, job in jobs.items():
        if _uses(job, _BUILD_ACTION):
            found.append(
                f"{PUBLISH}: job `{name}` builds wheels itself, outside the "
                "workflow that tests them"
            )
    wheel_jobs = {
        name: file
        for name, job in jobs.items()
        if (file := _called(job)) is not None
        and any(_uses(j, _BUILD_ACTION) for j in workflows[file]["jobs"].values())
    }
    if not wheel_jobs:
        found.append(f"{PUBLISH}: no job calls a workflow that builds wheels")
    for file in sorted(set(wheel_jobs.values())):
        found += _wheel_workflow_problems(file, workflows[file])
    for name in uploaders:
        missing = sorted(set(wheel_jobs) - _needed(jobs, name))
        if missing:
            found.append(f"{PUBLISH}: `{name}` uploads without needing {missing}")
        if _RUNS_AFTER_FAILURE.search(str(jobs[name].get("if", ""))):
            found.append(
                f"{PUBLISH}: `{name}`'s `if:` lets it run after a job it needs failed"
            )
    return found
