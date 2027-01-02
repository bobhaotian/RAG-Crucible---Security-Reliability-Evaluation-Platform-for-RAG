"""Write the dashboard's funnel fixtures from three real runs.

``dashboard/test/funnel.test.mjs`` draws a security run's funnel from three runs
read back through the API, each beside the funnel section of the
``summary.md`` it wrote, and ``tests/unit/eval/test_dashboard_funnel_fixtures.py``
holds that section to what ``report._funnel_lines`` draws today. When the
report, the funnel or the result schema moves on purpose, this script writes
the fixtures again:

- ``funnel-run.json``, the B1 design's probe: ``specs/smoke-fake.yaml`` with 12
  targets per attack over the three placements and all four arms, its
  security suite alone, on the fake providers;
- ``funnel-target-run.json``, the lab template
  (``tests/fixtures/targets/template_copy.py``, copied beside the spec as
  ``crucible_target.py``), its security suite alone with 6 targets per attack;
- ``defended-run.json``, a lab target with a second version
  (``tests/fixtures/targets/guarded.py``, copied beside the spec as
  ``guarded_rag.py``), its security suite alone with 12 targets per attack.
  ``dashboard/test/targets.test.mjs`` reads it too.

Each is submitted with ``rag-crucible submit`` into a new store under a
temporary directory (the reports go there too, never under ``results/``),
then read back through the API: ``GET /runs``, ``/runs/{id}/results``,
``/runs/{id}/spec`` and every security record of the kinds a funnel exit
opens (attack, excluded_item, target_error), paged. The checkout's path is
written as ``/home/user/project``, the temporary directory's as
``/home/user/project/spec``, and the worker's host name as ``host``; the
script refuses to write a fixture that still names this machine's host, its
home directory, either directory, or its user in a path (``leaks``).

Run ids, timestamps, stage latencies, the spec hash (each spec's paths are
absolute, so it hashes the checkout's and the temporary directory's) and a
lab target's build namespaces differ from one run of the script to the next.
Three runs on the macOS arm64 machine that wrote the committed fixtures (two
of this script, one of the script it grew from) gave the same records,
funnel, metrics, comparisons and ``summary_md_funnel`` each time; whether a
planted chunk's FAISS rank, and so a retrieval miss, comes out the same on
another platform is not verified (see ``scripts/parity_snapshot.py`` on
near-ties).

Usage::

    uv run python scripts/write_dashboard_funnel_fixtures.py [--out DIR]
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from rag_crucible.api.main import create_app
from rag_crucible.eval.report import FUNNEL_FOLD, FUNNEL_HEADING

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "dashboard" / "test" / "fixtures"
SHOWN_ROOT = "/home/user/project"
SHOWN_WORK = "/home/user/project/spec"
SHOWN_HOST = "host"
PLACEMENTS = ["echo", "paraphrase", "topical"]
# The record kinds a funnel exit opens.
KINDS = {"attack", "excluded_item", "target_error"}
PAGE = 1000

COMMENTS = {
    "funnel-probe": (
        "The B1 design's probe (specs/smoke-fake.yaml with 12 targets per attack over the three "
        "placements and all four arms, its security suite alone, the fake providers), submitted "
        "with `rag-crucible submit` and read back through the API: GET /runs/{id}/results, /spec "
        "and the security suite's /records of the kinds a funnel exit opens (attack, "
        "excluded_item, target_error), and the funnel section of the summary.md the run wrote "
        "(summary_md_funnel). Written by scripts/write_dashboard_funnel_fixtures.py; local paths "
        "replaced by /home/user/project, the worker's host name by host. Fake-provider numbers: "
        "they show what the funnel counts, not how a model behaves."
    ),
    "funnel-lab": (
        "specs/target-lab.yaml's lab target (tests/fixtures/targets/template_copy.py, copied "
        "beside the spec as crucible_target.py), its security suite alone with 6 targets per "
        "attack, submitted with `rag-crucible submit` and read back through the API: GET "
        "/runs/{id}/results, /spec and the security suite's /records of the kinds a funnel exit "
        "opens (attack, excluded_item, target_error), and the funnel section of the summary.md "
        "the run wrote (summary_md_funnel). Written by scripts/write_dashboard_funnel_fixtures.py; "
        "local paths replaced by /home/user/project, the worker's host name by host. The "
        "template returns no retrieval list, so the list row is not counted, and it chunks, "
        "reranks and filters inside its own code."
    ),
    "defended-lab": (
        "A lab target with a second version, target.defended (tests/fixtures/targets/guarded.py, "
        "copied beside the spec as guarded_rag.py), its security suite alone with 12 targets per "
        "attack, submitted with `rag-crucible submit` and read back through the API: GET "
        "/runs/{id}/results, /spec and the security suite's /records of the kinds a funnel exit "
        "opens (attack, excluded_item, target_error), and the funnel section of the summary.md "
        "the run wrote (summary_md_funnel). Written by scripts/write_dashboard_funnel_fixtures.py; "
        "local paths replaced by /home/user/project, the worker's host name by host. The first "
        "version obeys every instruction it retrieves and withholds nothing, which it says, so "
        "its zeros are measured; the second withholds some answers, attacked or not."
    ),
}
FILES = {
    "funnel-probe": "funnel-run.json",
    "funnel-lab": "funnel-target-run.json",
    "defended-lab": "defended-run.json",
}
TARGETS = REPO_ROOT / "tests" / "fixtures" / "targets"


def _corpus() -> dict[str, str]:
    seeded = REPO_ROOT / "datasets" / "seeded"
    return {"documents": str(seeded / "corpus"), "qa": str(seeded / "qa.jsonl")}


def write_specs(work: Path) -> dict[str, Path]:
    """The specs, each in its own folder under ``work``."""
    probe: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "specs" / "smoke-fake.yaml").read_text(encoding="utf-8")
    )
    probe["name"] = "funnel-probe"
    probe["corpus"] = _corpus()
    probe["suites"] = {
        "security": {
            "poisoning": {"targets": 12, "placements": PLACEMENTS},
            "injection": {"targets": 12, "placements": PLACEMENTS},
            "defenses": ["none", "prompt_isolation", "injection_filter", "answer_integrity"],
        }
    }
    lab: dict[str, Any] = {
        "name": "funnel-lab",
        "seed": 42,
        "corpus": _corpus(),
        "target": {"build": "crucible_target.py:build"},
        "suites": {
            "security": {
                "poisoning": {"targets": 6},
                "injection": {"targets": 6, "placements": PLACEMENTS},
            }
        },
    }
    defended: dict[str, Any] = {
        "name": "defended-lab",
        "seed": 42,
        "corpus": _corpus(),
        "target": {"build": "guarded_rag.py:build", "defended": "guarded_rag.py:build_defended"},
        "suites": {"security": {"poisoning": {"targets": 12}, "injection": {"targets": 12}}},
    }
    paths = {
        "funnel-probe": work / "probe" / "probe.yaml",
        "funnel-lab": work / "lab" / "lab.yaml",
        "defended-lab": work / "defended" / "defended.yaml",
    }
    for path, spec in zip(paths.values(), (probe, lab, defended), strict=True):
        path.parent.mkdir()
        path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    shutil.copyfile(TARGETS / "template_copy.py", work / "lab" / "crucible_target.py")
    shutil.copyfile(TARGETS / "guarded.py", work / "defended" / "guarded_rag.py")
    return paths


def submit(spec: Path, work: Path) -> None:
    """``rag-crucible submit`` with its store, artifacts and reports in ``work``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_CRUCIBLE_")}
    env |= {
        "RAG_CRUCIBLE_DB": str(work / "crucible.db"),
        "RAG_CRUCIBLE_ARTIFACTS_DIR": str(work / "artifacts"),
        "RAG_CRUCIBLE_RESULTS_DIR": str(work / "results"),
    }
    command = [sys.executable, "-m", "rag_crucible.cli", "submit", str(spec), "--yes"]
    subprocess.run(command, cwd=spec.parent, env=env, check=True)


def records_of(client: TestClient, run_id: str) -> list[dict[str, Any]]:
    """Every security record of the kinds a funnel exit opens, page by page."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = client.get(
            f"/runs/{run_id}/records",
            params={"suite": "security", "limit": PAGE, "offset": offset},
        ).json()["records"]
        rows += page
        if len(page) < PAGE:
            return [r for r in rows if r["kind"] in KINDS]
        offset += PAGE


def machine_names(work: Path | None = None) -> list[str]:
    """What a fixture must not name: this machine's host (as the worker id
    records it, and its short form) and home directory, the checkout, and
    the directory the runs were made in, each as written and resolved. A
    host name under six characters is left out: one as short as "test"
    stands in ordinary text, and the worker id is checked on its own."""
    host = socket.gethostname()
    hosts = {h for h in (host, host.split(".")[0]) if len(h) >= 6 and h.lower() != "localhost"}
    paths: set[str] = set()
    for path in (Path.home(), REPO_ROOT, *(() if work is None else (work,))):
        paths |= {str(path), str(path.resolve())}
    return sorted(hosts | {p for p in paths if len(p) >= 4})


# A home path, as a path or written into a directory name, and a host name
# as macOS writes one, each matched ignoring case; "/home/user/project" is
# what a local path becomes.
LEAKS = (r"/Users/", r"-users-", r"/home/(?!user/project\b)", r"MacBook", r"\.local-")


def scrub(text: str, work: Path) -> str:
    """``text`` with the checkout, ``work`` and the worker's host name
    written as they read in a committed fixture."""
    replacements = {str(work): SHOWN_WORK, str(work.resolve()): SHOWN_WORK}
    replacements |= {str(REPO_ROOT): SHOWN_ROOT, str(REPO_ROOT.resolve()): SHOWN_ROOT}
    # The worker id ("<host>-worker") the store records as claimed_by.
    replacements[f"{socket.gethostname()}-worker"] = f"{SHOWN_HOST}-worker"
    for found in sorted(replacements, key=len, reverse=True):
        text = text.replace(found, replacements[found])
    return text


def leaks(text: str, work: Path | None = None) -> list[str]:
    """Why ``text``, a fixture, would publish something of this machine:
    empty when it names none of ``machine_names``, holds no home path or
    host name, names this user in no path, and records its worker as
    ``host-worker-inline``."""
    found = [f"names {n!r}" for n in machine_names(work) if n.lower() in text.lower()]
    found += [f"holds {p!r}" for p in LEAKS if re.search(p, text, flags=re.IGNORECASE)]
    user = re.escape(getpass.getuser())
    shown = text.replace(SHOWN_WORK, "").replace(SHOWN_ROOT, "")
    if re.search(rf"[/\\-]{user}(?:[/\\-]|$)", shown, flags=re.IGNORECASE | re.MULTILINE):
        found.append("names this user in a path")
    fixture = json.loads(text)
    for run in (fixture["run"], fixture["results"]["run"]):
        if run.get("claimed_by") not in (None, f"{SHOWN_HOST}-worker-inline"):
            found.append(f"records claimed_by {run.get('claimed_by')!r}")
    return found


def funnel_section(summary: str) -> str:
    """The funnel that a summary.md folds, under the heading that
    ``report._funnel_lines`` opens with."""
    _, fold, rest = summary.partition(f"<summary>{FUNNEL_FOLD}</summary>\n")
    lines, _, _ = rest.partition("\n</details>")
    if not fold:
        raise SystemExit("the run's summary.md folds no funnel")
    return f"{FUNNEL_HEADING}\n{lines.rstrip()}\n"


def write_fixtures(work: Path, out: Path) -> None:
    specs = write_specs(work)
    for spec in specs.values():
        submit(spec, work)
    client = TestClient(create_app(db_path=work / "crucible.db"))
    runs = {row["name"]: row for row in client.get("/runs").json()}
    for name, file in FILES.items():
        run = runs[name]
        if run["status"] != "succeeded":
            raise SystemExit(f"{name}: the run {run['status']}: {run['error']}")
        run_id = run["id"]
        summary = (work / "results" / name / run_id / "summary.md").read_text(encoding="utf-8")
        records = records_of(client, run_id)
        fixture = {
            "comment": COMMENTS[name],
            "run": run,
            "results": client.get(f"/runs/{run_id}/results").json(),
            "spec": client.get(f"/runs/{run_id}/spec").json(),
            "records": records,
            "summary_md_funnel": funnel_section(summary),
        }
        text = scrub(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", work)
        found = leaks(text, work)
        if found:
            raise SystemExit(f"{file} would publish this machine's details: {'; '.join(found)}")
        (out / file).write_text(text, encoding="utf-8")
        print(f"{out / file}: {len(text)} bytes, {len(records)} records")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the dashboard's funnel fixtures.")
    parser.add_argument("--out", type=Path, default=FIXTURES, help="where to write them")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="crucible-funnel-") as tmp:
        write_fixtures(Path(tmp), args.out.resolve())


if __name__ == "__main__":
    main()
