"""The workflow docs/ci.md gives to copy runs, so it cannot rot (#76, step 1).

Its shell steps are taken from the page and run in a folder set up as the page
says, by the shell GitHub runs them in. The steps that need GitHub (the
checkout, the upload) and the install from PyPI are not run; what the page
says of them is held to what they name.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_crucible import __version__

REPO_ROOT = Path(__file__).resolve().parents[2]
_SECTION = (
    (REPO_ROOT / "docs" / "ci.md")
    .read_text(encoding="utf-8")
    .split("\n## A GitHub Actions workflow to copy\n", 1)[1]
    .split("\n## ", 1)[0]
)
_POLICY, _WORKFLOW = re.findall(r"```yaml\n(.*?)```", _SECTION, re.DOTALL)
WORKFLOW: dict[str, Any] = yaml.safe_load(_WORKFLOW)
[JOB] = WORKFLOW["jobs"].values()
STEPS: list[dict[str, Any]] = JOB["steps"]


def _run(command: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """``command`` as a GitHub ``run:`` step runs it on Linux."""
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    return subprocess.run(
        ["bash", "-e", "-c", command],
        cwd=cwd,
        env=os.environ | WORKFLOW["env"] | {"PATH": path} | env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(("min_value", "gated"), [("0.80", 0), ("0.90", 1)])
def test_the_workflow_gates_the_example_spec_and_shows_the_verdicts(
    tmp_path: Path, min_value: str, gated: int
) -> None:
    """As written the rule passes; at the value the page says fails, it does,
    and the report is there for the two steps after it."""
    assert "min_value: 0.80" in _POLICY and "at `min_value: 0.90` it fails" in _SECTION
    assert _run("rag-crucible init rag", tmp_path).returncode == 0
    spec = tmp_path / WORKFLOW["env"]["SPEC"]
    policy = _POLICY.replace("min_value: 0.80", f"min_value: {min_value}")
    spec.write_text(spec.read_text(encoding="utf-8") + "\n" + policy, encoding="utf-8")
    page = tmp_path / "summary-page.md"

    commands = [step["run"] for step in STEPS if "run" in step]
    assert commands[0].startswith("pip install ")
    ingest, evaluate, show = (
        _run(command, tmp_path, GITHUB_STEP_SUMMARY=str(page)) for command in commands[1:]
    )

    assert ingest.returncode == 0, ingest.stderr
    assert evaluate.returncode == gated, evaluate.stdout + evaluate.stderr
    assert show.returncode == 0, show.stderr
    verdict = "The run fails its `policy`: 1 failed." if gated else "The run passes its `policy`"
    assert verdict in page.read_text(encoding="utf-8")
    (upload,) = (s for s in STEPS if s.get("uses", "").startswith("actions/upload-artifact@"))
    assert (tmp_path / upload["with"]["path"] / "results.json").is_file()


def test_the_steps_after_a_failed_gate_still_run_and_wait_for_the_report() -> None:
    """GitHub skips a step after a failed one unless its ``if`` says not to,
    and a run that wrote no report has nothing for them to show."""
    evaluate = next(i for i, step in enumerate(STEPS) if "rag-crucible eval" in step.get("run", ""))
    after = STEPS[evaluate + 1 :]
    assert len(after) == 2
    for step in after:
        (guarded,) = re.findall(r"!cancelled\(\) && hashFiles\('([^']+)'\) != \'\'", step["if"])
        assert Path(guarded).parent == Path("rag-report")


def test_the_workflow_installs_this_version() -> None:
    """The page describes the build it is in, and an older one has no verdicts
    to show. A release's version bump moves the pin."""
    (install,) = (s["run"] for s in STEPS if s.get("run", "").startswith("pip install"))
    assert install == f'pip install "rag-crucible=={__version__}"'
