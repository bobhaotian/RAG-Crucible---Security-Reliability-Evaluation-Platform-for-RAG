"""scripts/write_dashboard_funnel_fixtures.py writes nothing of the machine it
ran on into a committed fixture: its scrub and its leak check on synthetic
text, and the committed fixtures checked on the machine running the tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import write_dashboard_funnel_fixtures as writer


def _fixture(claimed_by: str, note: str = "") -> str:
    run = {"id": "01M8XC4W18TGM3W7N0JS1B8XA1", "claimed_by": claimed_by}
    return json.dumps({"comment": note, "run": run, "results": {"run": run}}, indent=1)


@pytest.fixture
def alices_laptop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(writer.socket, "gethostname", lambda: "Alices-Laptop.example")
    monkeypatch.setattr(writer.getpass, "getuser", lambda: "alice")


@pytest.mark.usefixtures("alices_laptop")
def test_the_worker_host_is_written_as_host(tmp_path: Path) -> None:
    text = writer.scrub(_fixture("Alices-Laptop.example-worker-inline"), tmp_path)
    assert json.loads(text)["run"]["claimed_by"] == "host-worker-inline"
    assert json.loads(text)["results"]["run"]["claimed_by"] == "host-worker-inline"
    assert writer.leaks(text, tmp_path) == []


@pytest.mark.usefixtures("alices_laptop")
def test_the_run_directories_are_written_as_the_project(tmp_path: Path) -> None:
    note = f"{writer.REPO_ROOT}/datasets/seeded/corpus and {tmp_path}/lab/crucible_target.py"
    text = writer.scrub(_fixture("host-worker-inline", note), tmp_path)
    assert json.loads(text)["comment"] == (
        "/home/user/project/datasets/seeded/corpus and "
        "/home/user/project/spec/lab/crucible_target.py"
    )
    assert writer.leaks(text, tmp_path) == []


@pytest.mark.usefixtures("alices_laptop")
@pytest.mark.parametrize(
    "note",
    [
        "claimed by Alices-Laptop.example-worker",
        "built on Alices-Laptop",
        "/Users/alice/rag-crucible/datasets/seeded/corpus",
        "/home/alice/rag-crucible/datasets/seeded/corpus",
        # A home path as macOS writes it into a directory name, capital U
        # and all, built from two parts so that this file does not hold it.
        "/private/tmp/agent-501/-" + "Users-carol-rag-crucible/wt/run",
        "/srv/alice/rag-crucible",
        "Carols-MacBook-Pro.local-worker-inline",
    ],
)
def test_a_fixture_that_names_the_machine_is_refused(tmp_path: Path, note: str) -> None:
    assert writer.leaks(_fixture("host-worker-inline", note), tmp_path) != []


@pytest.mark.usefixtures("alices_laptop")
def test_a_worker_other_than_host_is_refused(tmp_path: Path) -> None:
    # Both places the API serves the run row: /runs and /runs/{id}/results.
    assert (
        writer.leaks(_fixture("ci-runner-7-worker-inline"), tmp_path)
        == ["records claimed_by 'ci-runner-7-worker-inline'"] * 2
    )


def test_a_short_host_name_is_not_read_in_ordinary_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A container named "test" would otherwise refuse every fixture that
    # names tests/fixtures; its worker id is still checked.
    monkeypatch.setattr(writer.socket, "gethostname", lambda: "test")
    note = "tests/fixtures/targets/template_copy.py"
    assert writer.leaks(_fixture("host-worker-inline", note), tmp_path) == []
    assert writer.leaks(_fixture("test-worker-inline", note), tmp_path) != []


def test_the_shown_project_path_is_no_leak_for_a_user_named_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(writer.getpass, "getuser", lambda: "user")
    note = "/home/user/project/spec/lab/crucible_target.py:build"
    assert writer.leaks(_fixture("host-worker-inline", note), tmp_path) == []


@pytest.mark.parametrize("file", sorted(writer.FILES.values()))
def test_the_committed_fixtures_name_nothing_of_this_machine(file: str) -> None:
    text = (writer.FIXTURES / file).read_text(encoding="utf-8")
    assert writer.leaks(text) == []
